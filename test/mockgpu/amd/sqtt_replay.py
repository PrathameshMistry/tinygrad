"""Replay a stored gfx1100 SQTT capture through the timing model and compare instruction timestamps with the hardware.

Measurement boundary ("SRAM-only"): the model receives the capture's off-chip events as pins
  - WAVESTART and WAVEEND of every wave on the traced WGP
  - the first instruction of every wave (instruction fetch)
  - every s_waitcnt that waits on scalar or vector memory, and the instruction after a taken branch
and predicts every other instruction issue. Only the predicted instructions of the traced SIMD are scored.

usage: python3 -m test.mockgpu.amd.sqtt_replay extra/sqtt/examples/gfx1100/profile_sync_run_0.pkl [...]
"""
from __future__ import annotations
import pickle, sys
from dataclasses import dataclass, field
from tinygrad.renderer.amd.dsl import Inst
from tinygrad.renderer.amd.sqtt import decode, map_insts, LAYOUT_HEADER, WAVESTART, WAVEEND
from tinygrad.viz.serve import amd_decode, get_arch, get_elf_section
from test.mockgpu.amd.sqtt_model import Wave, Timing, GFX1100, simulate, _classify

@dataclass
class Score:
  name: str
  scored: int = 0
  exact: int = 0
  within1: int = 0
  max_err: int = 0
  pinned: int = 0
  pin_late: int = 0
  misses: list[tuple[int, int, str, int, int]] = field(default_factory=list)  # (slot, pc, inst, hardware, model)
  # one step ahead: every traced instruction pinned to hardware, the model predicts each issue from the true state before it
  step_scored: int = 0
  step_exact: int = 0
  step_within1: int = 0
  step_misses: list[tuple[int, int, str, int, int]] = field(default_factory=list)
  def __str__(self) -> str:
    pct = lambda n: f"{100 * n / self.scored:5.1f}%" if self.scored else "  n/a"  # noqa: E731
    spct = lambda n: f"{100 * n / self.step_scored:5.1f}%" if self.step_scored else "  n/a"  # noqa: E731
    return (f"{self.name:30} free-running: {self.scored:4} scored, exact {pct(self.exact)}, |err|<=1 {pct(self.within1)}, max |err| {self.max_err:3}"
            f" | one step ahead: exact {spct(self.step_exact)}, |err|<=1 {spct(self.step_within1)} | {self.pinned} pinned off-chip events")

def program(lib:bytes) -> tuple[dict[int, Inst], int]:
  text = get_elf_section(lib, ".text")
  insts = amd_decode(text.content, get_arch("gfx1100"), text.header.sh_addr)
  return insts, text.header.sh_addr

def _full_path(insts:dict[int, Inst], mapped:list[int]) -> list[int]:
  """the dynamic path including the instructions without packets (s_delay_alu, s_endpgm) between the mapped pcs"""
  path: list[int] = []
  pc = next(iter(insts))
  for target in mapped:
    while pc != target and pc in insts and insts[pc].op_name == "S_DELAY_ALU":
      path.append(pc)
      pc += insts[pc].size()
    path.append(pc:=target)
    pc += insts[pc].size()
  while pc in insts:
    path.append(pc)
    if insts[pc].op_name == "S_ENDPGM": break
    pc += insts[pc].size()
  return path

def _offchip(insts:dict[int, Inst], path:list[int]) -> set[int]:
  """path indices whose issue depends on an off-chip event: s_waitcnt waiting on SMEM/VMEM, the instruction after a taken branch"""
  out: set[int] = set()
  pending: dict[str, list[bool]] = {"lgkm": [], "vm": [], "vs": []}  # in flight per counter, True for an off-chip op
  for i, pc in enumerate(path):
    op = _classify(insts[pc])
    if op.kind == "WAIT":
      for cnt, limit in zip(("vm", "lgkm", "vs"), op.wait):
        if len(pending[cnt]) > limit:
          waited, pending[cnt] = pending[cnt][:len(pending[cnt]) - limit], pending[cnt][len(pending[cnt]) - limit:]
          if any(waited): out.add(i)
    elif op.counter: pending[op.counter].append(op.kind != "LDS")
    if op.kind in ("BRANCH", "CALL") and i + 1 < len(path) and path[i + 1] != pc + insts[pc].size(): out.add(i + 1)
  return out

def replay(name:str, blob:bytes, lib:bytes, t:Timing=GFX1100) -> Score:
  score = _replay(name, blob, lib, t, step=False)
  step = _replay(name, blob, lib, t, step=True)
  score.step_scored, score.step_exact, score.step_within1, score.step_misses = step.scored, step.exact, step.within1, step.misses
  return score

def _replay(name:str, blob:bytes, lib:bytes, t:Timing, step:bool) -> Score:
  insts, base = program(lib)
  pk = list(decode(blob))
  traced = next(p.simd for p in pk if isinstance(p, LAYOUT_HEADER))
  # waves on the traced WGP, from their start/end tokens
  open_: dict[tuple[int, int], int] = {}
  spans: list[tuple[int, int, int, int]] = []  # (simd, slot, start, end)
  for p in pk:
    if isinstance(p, WAVESTART) and p.cu == 0: open_[(p.simd, p.wave)] = p._time
    elif isinstance(p, WAVEEND) and p.cu == 0 and (k:=(p.simd, p.wave)) in open_: spans.append((*k, open_.pop(k), p._time))
  spans.sort(key=lambda s: s[2])
  # hardware issue times of the traced SIMD, split into waves by the slot's [start, end]
  hw: dict[int, list[tuple[int, int]]] = {}  # span index -> [(pc, time)]
  for p, info in map_insts(blob, lib, "gfx1100"):
    if info is None: continue
    span = next(i for i, (simd, slot, st, en) in enumerate(spans) if simd == traced and slot == info.wave and st <= p._time <= en)
    hw.setdefault(span, []).append((info.pc - base, p._time))
  rel = {pc - base: inst for pc, inst in insts.items()}
  waves: list[Wave] = []
  score = Score(name)
  if not hw: return score  # no instruction token on the traced SIMD (an s_endpgm-only kernel), nothing to compare
  ref = next(iter(hw.values()))
  for i, (simd, slot, start, end) in enumerate(spans):
    times = hw.get(i, ref)
    path = _full_path(rel, [pc for pc, _ in times])
    # same workgroup when the waves started in consecutive cycles (sync: 4 waves 1 cycle apart, gemm: 1 wave per workgroup)
    wg = waves[-1].wg if waves and start - waves[-1].start <= 2 else i
    w = Wave(i, wg, 0, 0, simd, slot, start, path, end_pin=end)
    issued = [j for j, pc in enumerate(path) if _classify(rel[pc]).packet is not None]
    pin_idx = {issued[0]} | _offchip(rel, path)
    offchip = {j for j in pin_idx if j in issued}
    if i in hw: w.pins = {j: times[issued.index(j)][1] for j in (issued if step else offchip)}
    else:  # a wave on another SIMD: shift the pins of the traced wave that started closest to it
      j = min(hw, key=lambda k: abs(spans[k][2] - start))
      w.pins = {k: v - spans[j][2] + start for k, v in waves[j].pins.items()} if j < len(waves) else {}
    waves.append(w)
  # waves of untraced SIMDs that started before their reference got their pins above, the rest need a second pass
  for i, w in enumerate(waves):
    if i not in hw and not w.pins:
      j = min(hw, key=lambda k: abs(spans[k][2] - w.start))
      w.pins = {k: v - waves[j].start + w.start for k, v in waves[j].pins.items()}
  simulate(rel, waves, t)
  for i, w in enumerate(waves):
    if i not in hw: continue
    issued = [j for j, pc in enumerate(w.path or []) if _classify(rel[pc]).packet is not None]
    offchip = {issued[0]} | _offchip(rel, w.path or [])
    score.pinned += len(offchip & set(issued))
    score.pin_late += w.pin_late
    for j, (pc, ht) in zip(issued, hw[i]):
      if j in offchip: continue
      err = (w.predicted[j] if step else w.issue[j]) - ht
      score.scored += 1
      score.exact += err == 0
      score.within1 += abs(err) <= 1
      score.max_err = max(score.max_err, abs(err))
      if err: score.misses.append((w.slot, pc, str(rel[pc])[:48], ht, ht + err))
  return score

def replay_file(path:str, t:Timing=GFX1100) -> list[Score]:
  with open(path, "rb") as f: data = pickle.load(f)
  libs = {e.tag: e.lib for e in data if type(e).__name__ == "ProfileProgramEvent"}
  out = []
  for e in data:
    if type(e).__name__ != "ProfileSQTTEvent" or not e.itrace: continue
    if not any(isinstance(p, WAVESTART) and p.cu == 0 for p in decode(e.blob)): continue
    out.append(replay(f"{path.rsplit('/', 1)[-1]} se{e.se}", e.blob, libs[e.kern], t))
  return out

if __name__ == "__main__":
  for path in sys.argv[1:]:
    for s in replay_file(path):
      print(s)
      for m in s.step_misses[:40]: print(f"    one step: slot {m[0]} {m[1]:#06x} {m[2]:48} hw {m[3]} model {m[4]} ({m[4] - m[3]:+d})")
