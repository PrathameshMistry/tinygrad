"""Cycle model of the RDNA3 (gfx1100) wave scheduler, the source of the SQTT traces the mock GPU writes.

The emulator (emu.py) records the instruction path every wave took. simulate() schedules those paths on a model of one
WGP: 4 SIMDs, each issuing at most one instruction per port per cycle, oldest wave first, with a shared LDS port.
sqtt_blob() turns the schedule into the packets tinygrad/renderer/amd/sqtt.py decodes.

Scope is SRAM-only timing: SALU, VALU, LDS, s_waitcnt, s_barrier and branches. The off-chip events (instruction fetch,
scalar and vector memory, store acknowledgement) use the fixed latencies in GFX1100. A replay (sqtt_replay.py) pins those
events to the times a hardware capture measured, so only the on-chip rules are compared against hardware.

Every latency is a field of Timing, with the capture in extra/sqtt/examples/gfx1100 it was read from.

Known gaps, visible in the replay scores:
  - VALUINST -> ALUEXEC is 9 cycles in the model, 8 to 10 on hardware with no rule found, so issues that wait on a VALU result (DS/VMEM
    issue, s_cbranch_execz) can be a cycle or two off
  - the LDS arbiter between the WGP's two CUs: the hardware does not serve requests in arrival order (sync capture), the model does
  - WAVERDY, PERF, UTILCTR, REG, EVENT, SNAPSHOT and TS_WAVE_STATE packets are not generated
  - transcendental, 64 bit float, FLAT and wide DS store timing have no capture to calibrate on
"""
from __future__ import annotations
import functools, itertools
from dataclasses import dataclass, field
from tinygrad.renderer.amd.dsl import Inst, Reg
from tinygrad.renderer.amd.sqtt import (InstOp, AluSrc, MemSrc, PacketType, LAYOUT_HEADER, WAVESTART, WAVEEND, INST, VALUINST, IMMEDIATE,
                                        IMMEDIATE_MASK, ALUEXEC, VMEMEXEC, timed_packets, encode)

# ═══════════════════════════════════════════════════════════════════════════════
# LATENCIES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Timing:
  # on-chip, compared with hardware by sqtt_replay
  valu_dep: int = 5          # s_delay_alu VALU_DEP_n: issue >= issue of the n-th last VALU + 5 (gemm v_add_f32 chain, every link +5)
  salu_dep: int = 1          # s_delay_alu SALU_CYCLE_n: issue >= last SALU issue + 1 + n (gemm s_ashr/s_lshl_b64 +2)
  trans_dep: int = 9         # s_delay_alu TRANS32_DEP_n. NOT CALIBRATED: no transcendental op in the captures
  valu_exec: int = 9         # VALUINST -> ALUEXEC (gemm: 90 of 150 VALUs, the rest 8 or 10)
  vopd_exec: int = 8         # VOPD VALUINST -> ALUEXEC (gemm: 5 of 5)
  valu_fwd: int = 5          # ALUEXEC of a VALU -> ALUEXEC of a VALU reading its VGPR result (sync v_mov -> v_cndmask). SGPRs (the VCC
                             # carry of v_add_co_u32 -> v_add_co_ci_u32) forward with no stall (gemm, 4 ALUEXECs in consecutive cycles)
  mem_after_valu: int = 9    # DS/VMEM issue >= ALUEXEC of the wave's last VALU + 9 (sync ds_store/ds_load, gemm ds_store, plus/call global_store)
  exec_after_valu: int = 9   # s_cbranch_exec*/vcc* issue >= ALUEXEC of the VALU writing EXEC/VCC + 9 (gemm v_cmpx -> s_cbranch_execz)
  salu_exec: int = 4         # INST SALU or SMEM_RD -> ALUEXEC SALU (gemm: 136 of 180, the rest 2 or 5)
  mem_after_salu: int = 9    # VMEM/SMEM issue >= last SALU issue + 9 (gemm s_lshl_b32 -> s_load_b64)
  salu_after_valu_sgpr: int = 7  # SALU issue >= issue of the last VALU writing an SGPR (VCC) + 7 (gemm v_add_co_ci -> s_mov_b32, 5 waves)
  valu_after_ds: int = 7     # VALU writing a VGPR named by a DS instruction in flight >= DS issue + 7 (gemm ds_load_b128 -> v_add_f32 v0)
  vopd_gap: int = 2          # VOPD issue >= previous issue of the wave + 2 (gemm, 5 of 5 VOPDs)
  not_taken: int = 3         # s_cbranch not taken -> next issue (gemm JUMP_NO -> ds_load +3)
  imm_after_mem: int = 3     # IMMEDIATE-class issue >= DS/VMEM issue + 3 (gemm ds_load -> s_waitcnt, global_load -> s_clause)
  lds_issue_exec: int = 3    # DS issue -> VMEMEXEC LDS when the port is free (sync, gemm)
  lds_store: int = 30        # VMEMEXEC -> lgkmcnt decrement, stores (sync x2, gemm)
  lds_load: int = 28         # VMEMEXEC -> lgkmcnt decrement, b32 loads (sync x2), +2 per extra dword (gemm b128 loads: 34)
  lds_store_port: int = 2    # LDS port cycles per dword of a wave32 store (sync: stores 2 apart)
  lds_load_port: int = 1     # LDS port cycles per wave32 load (sync b32 and gemm b128 loads 1 apart)
  lds_return: int = 256      # LDS return path bytes per cycle shared by the WGP, a wave32 b128 load takes 2 cycles (gemm b128 loads under contention)
  barrier: int = 14          # last s_barrier issue in the workgroup -> first issue after it (sync)
  sgpr_data: int = 2         # lgkmcnt decrement of an SMEM load -> issue of an instruction reading its SGPRs (gemm, plus +2)
  vgpr_data: int = 1         # lgkmcnt/vmcnt decrement of a load -> issue of an instruction reading its VGPRs (gemm +1)
  vmem_issue_exec: int = 3   # VMEM issue -> VMEMEXEC VMEM (plus, call)
  vmem_port: int = 2         # VMEM port cycles per op (gemm VMEMEXEC 2 apart)
  # off-chip, pinned to measured values in a replay. These defaults are typical values from the captures, not a model of memory
  ifetch: int = 450          # WAVESTART -> first issue (sync 416, gemm 476..554)
  taken: int = 30            # taken branch -> next issue (call s_call 30)
  smem: int = 900            # SMEM issue -> lgkmcnt decrement (sync 891, gemm 1345)
  vmem: int = 800            # VMEM load issue -> vmcnt decrement (plus 786, gemm 1478)
  store_ack: int = 325       # VMEMEXEC of the last store -> WAVEEND (plus 327, sync 325..327, gemm 323)
  end: int = 20              # s_endpgm with no store in flight -> WAVEEND. NOT CALIBRATED
  wave_launch: int = 16      # WAVESTART spacing between workgroups on one SE (gemm 15..18)

GFX1100 = Timing()

# ═══════════════════════════════════════════════════════════════════════════════
# INSTRUCTION CLASSES
# ═══════════════════════════════════════════════════════════════════════════════

VCC, EXEC, NULL_REG = 106, 126, 124
WAITING = 1 << 62  # barrier_until of a wave whose workgroup is still arriving
# issue ports: one instruction per SIMD per cycle each. IMMEDIATE-class instructions have no limit, the hardware merges them into IMMEDIATE_MASK,
# and s_endpgm emits no token
_PORT = {"VALU": "VALU", "SALU": "SALU", "SMEM": "SMEM", "VMEM": "VMEM", "LDS": "LDS", "BRANCH": "BRANCH", "CALL": "BRANCH", "BARRIER": "BRANCH",
         "END": "END"}
UNLIMITED = ("IMM", "END")

@dataclass(frozen=True)
class Op:
  kind: str                  # VALU SALU SMEM VMEM LDS WAIT IMM BARRIER BRANCH CALL DELAY END
  packet: InstOp|str|None    # InstOp for an INST packet, "VALUINST"/"IMMEDIATE", None when the hardware emits nothing
  cycles: int = 1            # issue cycles (VALUB_2 is 2)
  reads: frozenset[int] = frozenset()   # register numbers: SGPR 0..255, VGPR 256+
  writes: frozenset[int] = frozenset()
  load: bool = False         # memory op returning data
  dwords: int = 1            # lane data size of a memory op
  counter: str = ""          # lgkm, vm or vs for memory ops
  wait: tuple[int, int, int] = (63, 63, 63)  # s_waitcnt (vmcnt, lgkmcnt, vscnt)
  nop: int = 0               # s_nop extra cycles
  delay: int = 0             # s_delay_alu simm16

  @property
  def port(self) -> str: return _PORT.get(self.kind, "IMM")
  @property
  def other(self) -> InstOp|None:
    """the INST op the hardware reports when a wave on another SIMD of the traced WGP issues this memory op"""
    if not isinstance(self.packet, InstOp) or self.kind not in ("LDS", "VMEM"): return None
    name, n = self.packet.name, int(self.packet.name.rsplit("_", 1)[-1]) if self.packet.name[-1].isdigit() else 1
    group = "LDS" if name.startswith("LDS") else "FLAT" if name.startswith("FLAT") else "VMEM"
    return next((op for op in InstOp if op.name == f"OTHER_{group}_{n}"), None)

def _regs(inst:Inst, names) -> frozenset[int]:
  out: set[int] = set()
  for name in names:
    if isinstance(val:=getattr(inst, name, None), Reg) and val.offset != NULL_REG:
      out.update(range(val.offset, val.offset + max(val.sz, inst.op_regs.get(name, 1))))
  return frozenset(out)

_SHIFT64 = {"V_LSHLREV_B64", "V_LSHRREV_B64", "V_ASHRREV_I64"}
_MAD64 = {"V_MAD_U64_U32", "V_MAD_I64_I32"}
_TRANS = ("V_EXP_", "V_LOG_", "V_RCP_", "V_RSQ_", "V_SQRT_", "V_SIN_", "V_COS_")

@functools.cache
def _classify(inst:Inst) -> Op:
  """packet and timing class of an RDNA3 instruction. The packet choice is checked against every instruction in the stored captures
  (test_sqtt_model.TestClassifyMatchesHardware). VALUB_4/VALUB_16/VALUT_4, FLAT and DS stores wider than b32 never appear there"""
  cls, name = type(inst).__name__.removesuffix("_LIT"), getattr(inst, "op_name", "").removesuffix("_E32").removesuffix("_E64")
  if cls == "VOPD":
    accumulate = _regs(inst, ("vdsty",)) if "FMAC" in getattr(inst, "opy").name else frozenset()
    return Op("VALU", "VALUINST", reads=_regs(inst, ("srcx0", "vsrcx1", "srcy0", "vsrcy1")) | accumulate, writes=_regs(inst, ("vdstx", "vdsty")))
  ops = inst.operands
  reads, writes = _regs(inst, [n for n in ops if n not in ("vdst", "sdst", "sdata")]), _regs(inst, [n for n in ops if n in ("vdst", "sdst")])
  if cls.startswith(("VOP", "VINTERP")):
    if cls.startswith("VOPC"): writes |= {EXEC} if name.startswith("V_CMPX") else {VCC}
    if name in ("V_CNDMASK_B32", "V_ADD_CO_CI_U32", "V_SUB_CO_CI_U32", "V_SUBREV_CO_CI_U32") and cls.startswith("VOP2"): reads |= {VCC}
    if "_CO_" in name and cls.startswith("VOP2"): writes |= {VCC}
    packet: InstOp|str = "VALUINST"
    if cls.startswith("VINTERP"): packet = InstOp.VINTERP
    elif name.startswith("V_CMPX"): packet = InstOp.VALU1_WR_EXEC
    elif name in _SHIFT64: packet = InstOp.VALUB_2
    elif name in _MAD64: packet = InstOp.VALUB_4
    elif "_F64" in name: packet = InstOp.VALUB_16
    elif name.startswith(_TRANS): packet = InstOp.VALUT_4
    # VALUB_n issue for n cycles (gemm: VALUB_2 2 apart). Transcendentals are taken as 1 cycle, NOT CALIBRATED
    cycles = int(packet.name.rsplit("_", 1)[-1]) if isinstance(packet, InstOp) and packet.name.startswith("VALUB") else 1
    return Op("VALU", packet, cycles, reads, writes)
  if cls == "SMEM": return Op("SMEM", InstOp.SMEM_RD, reads=reads, writes=_regs(inst, ("sdata",)), load=True, counter="lgkm")
  if cls == "DS":
    dwords = max(1, inst.op_regs.get("vdst" if "vdst" in ops else "data0", 1)) * (2 if "2ADDR" in name else 1)
    if "vdst" in ops: return Op("LDS", InstOp.LDS_RD, reads=reads, writes=writes, load=True, dwords=dwords, counter="lgkm")
    wr = 1 if name.startswith(("DS_STORE_ADDTID", "DS_APPEND", "DS_CONSUME")) else 1 + min(dwords, 4)
    return Op("LDS", InstOp[f"LDS_WR_{wr}"], reads=reads, dwords=dwords, counter="lgkm")
  if cls in ("GLOBAL", "FLAT", "SCRATCH"):
    saddr = isinstance(sa:=getattr(inst, "saddr", None), Reg) and sa.offset != NULL_REG
    if "vdst" in ops:
      packet = InstOp.FLAT_RD_2 if cls == "FLAT" else InstOp.SGMEM_RD_1 if saddr else InstOp.SGMEM_RD_2
      return Op("VMEM", packet, reads=reads, writes=writes, load=True, dwords=inst.op_regs["vdst"], counter="vm")
    dwords = inst.op_regs.get("data", 1)
    packet = InstOp[f"FLAT_WR_{2 + dwords}"] if cls == "FLAT" else InstOp[f"SGMEM_WR_{1 + dwords + (not saddr)}"]
    return Op("VMEM", packet, reads=reads, dwords=dwords, counter="vs")
  if cls == "SOPP":
    simm = getattr(inst, "simm16") & 0xffff
    if name == "S_ENDPGM": return Op("END", None)
    if name == "S_DELAY_ALU": return Op("DELAY", None, delay=simm)
    if name == "S_BARRIER": return Op("BARRIER", InstOp.BARRIER)
    if name in ("S_SENDMSG", "S_SENDMSGHALT"): return Op("IMM", InstOp.MESSAGE)
    if name.startswith(("S_BRANCH", "S_CBRANCH")):
      return Op("BRANCH", InstOp.JUMP, reads=frozenset({VCC} if "VCC" in name else {EXEC} if "EXEC" in name else ()))
    if name == "S_WAITCNT": return Op("WAIT", "IMMEDIATE", wait=((simm >> 10) & 0x3f, (simm >> 4) & 0x3f, 63))
    return Op("IMM", "IMMEDIATE", nop=simm & 0xf if name == "S_NOP" else 0)
  if cls == "SOPK" and name.startswith("S_WAITCNT_"):
    cnt = getattr(inst, "simm16") & 0xffff
    return Op("WAIT", "IMMEDIATE", wait=tuple(cnt if name.endswith(c) else 63 for c in ("VMCNT", "LGKMCNT", "VSCNT")))  # type: ignore[arg-type]
  if name in ("S_CALL_B64", "S_SETPC_B64", "S_SWAPPC_B64"): return Op("CALL", InstOp.CALL, reads=reads, writes=writes)
  if cls.startswith("SOP"): return Op("SALU", InstOp.SALU_WR_EXEC if "SAVEEXEC" in name else InstOp.SALU, reads=reads, writes=writes)
  raise NotImplementedError(f"sqtt model: no timing for {cls} {name}")

# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Wave:
  """one wave to schedule. pins maps a path index to the cycle it must issue at, end_pin the WAVEEND cycle (replay of off-chip events)"""
  wid: int                     # dispatch order, lower is older
  wg: int
  se: int
  cu: int                      # wgp | sa << 3, as in the WAVESTART packet
  simd: int
  slot: int
  start: int
  path: list[int]|None         # executed pcs, None if the emulator did not record it
  pins: dict[int, int] = field(default_factory=dict)
  end_pin: int|None = None
  # filled in by simulate
  issue: list[int] = field(default_factory=list)       # issue cycle per path entry, -1 for s_delay_alu
  end: int = 0
  alu: list[tuple[int, str]] = field(default_factory=list)          # (ALUEXEC cycle, "VALU"/"SALU")
  mem: list[tuple[int, str]] = field(default_factory=list)          # (VMEMEXEC cycle, "LDS"/"VMEM")
  pin_late: int = 0            # pinned instructions the model wanted to issue later than the pin
  predicted: dict[int, int] = field(default_factory=dict)  # path index -> the model's own issue cycle for a pinned instruction

class _WaveState:
  def __init__(self, w:Wave, insts:dict[int, Inst], t:Timing, wgp:_WGP|None=None):
    self.w, self.t, self.idx, self.wgp = w, t, 0, wgp if wgp is not None else _WGP(t, [])
    self.ops = [_classify(insts[pc]) for pc in w.path or []]
    self.pcs, self.insts = w.path or [], insts
    w.issue, w.alu, w.mem, w.pin_late, w.predicted = [-1] * len(self.ops), [], [], 0, {}
    self.not_before = w.start + t.ifetch        # earliest next issue from the previous instruction
    self.last_issue = -1 << 30
    self.valu_issue: list[int] = []              # issue cycles of VALUs, for VALU_DEP_n
    self.trans_issue: list[int] = []
    self.salu_issue = self.last_mem = self.valu_sgpr_issue = -1 << 30
    self.ds_war: dict[int, int] = {}             # VGPR -> issue of the last DS instruction naming it
    self.valu_done = -1 << 30                    # ALUEXEC of the last VALU
    self.reg_exec: dict[int, int] = {}           # register -> ALUEXEC of the VALU that wrote it last
    self.reg_data: dict[int, int] = {}           # register -> cycle the data of a load is readable
    self.pending: dict[str, list[tuple[int, frozenset[int], int]]] = {"lgkm": [], "vm": [], "vs": []}  # (decrement cycle, regs, data delay)
    self.acks: list[int] = []
    self.delays: dict[int, list[int]] = {}       # path index -> s_delay_alu instids that apply to it
    self.barrier_until: int|None = None          # None: not waiting on a barrier, inf while the workgroup arrives
    self.done = w.path is None or not self.ops
    self._skip_delays()

  def _skip_delays(self):
    while self.idx < len(self.ops) and self.ops[self.idx].kind == "DELAY":
      d = self.ops[self.idx].delay
      # instid0 applies to the next instruction, instid1 to the one InstSkip later (skip 0 means the same one)
      self.delays.setdefault(self.idx + 1, []).append(d & 0xf)
      if (d >> 7) & 0xf: self.delays.setdefault(self.idx + 1 + ((d >> 4) & 0x7), []).append((d >> 7) & 0xf)
      self.idx += 1

  @property
  def op(self) -> Op: return self.ops[self.idx]

  def earliest(self) -> int:
    """earliest cycle the next instruction can issue, ignoring port conflicts"""
    if (pin:=self.w.pins.get(self.idx)) is not None: return pin
    op, t, e = self.op, self.t, max(self.not_before, self.barrier_until or 0)
    for d in self.delays.get(self.idx, []):
      if 1 <= d <= 4 and len(self.valu_issue) >= d: e = max(e, self.valu_issue[-d] + t.valu_dep)
      elif 5 <= d <= 7 and len(self.trans_issue) >= d - 4: e = max(e, self.trans_issue[-(d - 4)] + t.trans_dep)
      elif d == 8 and self.valu_issue: e = max(e, self.valu_issue[-1] + 2)  # FMA_ACCUM_CYCLE_1, NOT CALIBRATED
      elif 9 <= d <= 11: e = max(e, self.salu_issue + t.salu_dep + d - 8)
    if op.kind in ("LDS", "VMEM"): e = max(e, self.valu_done + t.mem_after_valu)
    if op.kind == "SALU": e = max(e, self.valu_sgpr_issue + t.salu_after_valu_sgpr)
    if op.kind == "VALU":
      e = max([e] + [self.ds_war[r] + t.valu_after_ds for r in op.writes if r in self.ds_war])
      if op.packet == "VALUINST" and type(self.insts[self.pcs[self.idx]]).__name__ == "VOPD": e = max(e, self.last_issue + t.vopd_gap)
    if op.kind in ("VMEM", "SMEM"): e = max(e, self.salu_issue + t.mem_after_salu)
    if op.kind == "BRANCH" and op.reads: e = max(e, max((self.reg_exec.get(r, -1 << 30) for r in op.reads)) + t.exec_after_valu)
    if op.port == "IMM": e = max(e, self.last_mem + t.imm_after_mem)
    if op.port not in UNLIMITED: e = max(e, self.wgp.port_free.get((self.w.simd, op.port), 0))
    if op.kind == "WAIT":
      for cnt, limit in zip(("vm", "lgkm", "vs"), op.wait):
        if len(p:=sorted(x[0] for x in self.pending[cnt])) > limit: e = max(e, p[len(p) - limit - 1])
    return max([e] + [self.reg_data[r] for r in op.reads if r in self.reg_data])

  def issue(self, now:int, wgp:_WGP):
    op, t, w = self.op, self.t, self.w
    if (pin:=w.pins.get(self.idx)) is not None:
      w.predicted[self.idx] = model = self._model_earliest()
      w.pin_late += model > pin
    if op.kind == "WAIT" and pin is not None:
      # a replayed wait on memory: the ops it waited for finished no later than the measured release
      for cnt, limit in zip(("vm", "lgkm", "vs"), op.wait):
        for x in sorted(self.pending[cnt])[:max(0, len(self.pending[cnt]) - limit)]:
          self.pending[cnt][self.pending[cnt].index(x)] = (now, x[1], x[2])
          self.reg_data.update({r: now + x[2] for r in x[1]})
    w.issue[self.idx], self.not_before, self.barrier_until, self.last_issue = now, now + op.cycles + op.nop, None, now
    if op.port not in UNLIMITED: wgp.port_free[(w.simd, op.port)] = now + op.cycles
    if op.kind == "END": return self._finish(now)
    for cnt in self.pending: self.pending[cnt] = [x for x in self.pending[cnt] if x[0] > now]
    if op.kind == "VALU":
      start = max([now + (t.vopd_exec if type(self.insts[self.pcs[self.idx]]).__name__ == "VOPD" else t.valu_exec) + op.cycles - 1,
                   wgp.valu_free[w.simd]] + [self.reg_exec[r] + (t.valu_fwd if r >= 256 else 1) for r in op.reads if r in self.reg_exec])
      wgp.valu_free[w.simd] = start + op.cycles
      self.valu_done = start
      self.reg_exec.update({r: start for r in op.writes})
      self.valu_issue.append(now)
      if any(r < 256 for r in op.writes): self.valu_sgpr_issue = now
      if op.packet is InstOp.VALUT_4: self.trans_issue.append(now)
      w.alu.append((start, "VALU"))
    elif op.kind == "SALU":
      self.salu_issue = now
      w.alu.append((now + t.salu_exec, "SALU"))
    elif op.kind == "SMEM":
      w.alu.append((now + t.salu_exec, "SALU"))
      done = now + t.smem
      self.pending["lgkm"].append((done, op.writes, t.sgpr_data))
      self.reg_data.update({r: done + t.sgpr_data for r in op.writes})
    elif op.kind == "LDS":
      start = max(now + t.lds_issue_exec, wgp.lds_free)
      wgp.lds_free = start + (t.lds_load_port if op.load else t.lds_store_port * op.dwords)
      done = start + (t.lds_load + 2 * (op.dwords - 1) if op.load else t.lds_store)
      if op.load: wgp.lds_ret_free = done = max(done, wgp.lds_ret_free + -(-op.dwords * 4 * 32 // t.lds_return))
      self.pending["lgkm"].append((done, op.writes, t.vgpr_data))
      self.reg_data.update({r: done + t.vgpr_data for r in op.writes})
      self.ds_war.update({r: now for r in _regs(self.insts[self.pcs[self.idx]], ("addr", "data0", "data1"))})
      self.last_mem = now
      w.mem.append((start, "LDS"))
    elif op.kind == "VMEM":
      start = max(now + t.vmem_issue_exec, wgp.vmem_free)
      wgp.vmem_free = start + t.vmem_port
      if op.load:
        done = now + t.vmem
        self.pending["vm"].append((done, op.writes, t.vgpr_data))
        self.reg_data.update({r: done + t.vgpr_data for r in op.writes})
      else:
        self.pending["vs"].append((start + t.store_ack, frozenset(), 0))
        self.acks.append(start + t.store_ack)
      w.mem.append((start, "VMEM"))
      self.last_mem = now
    elif op.kind == "BARRIER":
      self.barrier_until = WAITING
      wgp.arrive(self, now)
    elif op.kind in ("BRANCH", "CALL"):
      taken = self.idx + 1 < len(self.pcs) and self.pcs[self.idx + 1] != self.pcs[self.idx] + self.insts[self.pcs[self.idx]].size()
      self.not_before = now + (t.taken if taken or op.kind == "CALL" else t.not_taken)
    self.idx += 1
    self._skip_delays()
    if self.idx >= len(self.ops): self._finish(self.not_before)  # a path that stops without s_endpgm

  def _model_earliest(self) -> int:
    pins, self.w.pins = self.w.pins, {}
    try: return self.earliest()
    finally: self.w.pins = pins

  def _finish(self, now:int):
    """s_endpgm issued at now: the wave ends once its stores are acknowledged"""
    self.done = True
    self.w.end = self.w.end_pin if self.w.end_pin is not None else max([now + self.t.end] + self.acks)

class _WGP:
  """shared state of one WGP: the 4 SIMDs' VALU pipelines, the LDS and VMEM ports and the workgroup barriers"""
  def __init__(self, t:Timing, waves:list[_WaveState]):
    self.t, self.valu_free, self.lds_free, self.vmem_free, self.lds_ret_free = t, [0] * 4, 0, 0, 0
    self.port_free: dict[tuple[int, str], int] = {}  # (simd, port) -> first free cycle, for ops issuing over several cycles
    self.group: dict[int, list[_WaveState]] = {}
    self.arrived: dict[int, list[int]] = {}
    self.add(waves)
  def add(self, waves:list[_WaveState]):
    for s in waves: self.group.setdefault(s.w.wg, []).append(s)
  def arrive(self, s:_WaveState, now:int):
    (arr:=self.arrived.setdefault(s.w.wg, [])).append(now)
    if len(arr) == len(members:=[m for m in self.group[s.w.wg] if not m.done or m is s]):
      for m in members: m.barrier_until = max(arr) + self.t.barrier
      self.arrived[s.w.wg] = []

def simulate(insts:dict[int, Inst], waves:list[Wave], t:Timing=GFX1100) -> list[Wave]:
  """schedule every wave, filling in issue, end, alu and mem. Waves on different WGPs don't interact.
  A wave whose (simd, slot) is still taken by an older wave starts the cycle after that wave's WAVEEND"""
  for _, group in itertools.groupby(sorted(waves, key=lambda w: (w.se, w.cu, w.wid)), key=lambda w: (w.se, w.cu)):
    wgp = _WGP(t, [])
    states = [_WaveState(w, insts, t, wgp) for w in group]
    wgp.add(states)
    queued: dict[tuple[int, int], list[_WaveState]] = {}
    for s in states: queued.setdefault((s.w.simd, s.w.slot), []).append(s)
    live: list[_WaveState] = []
    def launch(s:_WaveState, after:int):
      if after >= s.w.start: s.w.start, s.not_before = after + 1, after + 1 + t.ifetch
      if s.done: retire(s, s.w.end_pin if s.w.end_pin is not None else s.w.start + t.ifetch + t.end)
      else: live.append(s)
    def retire(s:_WaveState, end:int):
      s.w.end = end
      if (nxt:=queued[(s.w.simd, s.w.slot)]): launch(nxt.pop(0), end)
    for q in queued.values(): launch(q.pop(0), -1 << 30)
    now = min((s.earliest() for s in live), default=0)
    while live:
      issued = False
      for simd in range(4):
        used: set[str] = set()
        for s in sorted((s for s in live if s.w.simd == simd and not s.done), key=lambda s: s.w.wid):
          if s.earliest() > now or ((port:=s.op.port) not in UNLIMITED and port in used): continue
          s.issue(now, wgp)
          used.add(port)
          issued = True
          if s.done: retire(s, s.w.end)
      live = [s for s in live if not s.done]
      if not issued and live and (nxt:=min(s.earliest() for s in live)) >= WAITING:
        raise RuntimeError(f"sqtt model: workgroup {live[0].w.wg} waits on a barrier that its other waves never reach")
      now = now + 1 if issued or not live else max(now + 1, nxt)
  return waves

# ═══════════════════════════════════════════════════════════════════════════════
# DISPATCH
# ═══════════════════════════════════════════════════════════════════════════════

CUS = (0, 1, 2, 3, 8, 9, 10, 11)  # WGP ids of one gfx1100 shader engine as WAVESTART reports them: wgp | sa << 3
SLOTS = 16                        # waves per SIMD

def dispatch(paths:list[list[int]|None], n_waves:int, n_se:int, start:int, first_se:int=0, cu_masks:dict[int, int]|None=None,
             t:Timing=GFX1100) -> list[Wave]:
  """place the waves of a dispatch, paths in workgroup-major order: workgroups go round robin over the shader engines starting at first_se,
  then over the WGPs of a shader engine. The waves of a workgroup alternate between the WGP's two CUs (SIMD 0 and 2, as the sync capture
  shows), the next workgroup on the WGP uses SIMD 1 and 3. cu_masks[se] is COMPUTE_STATIC_THREAD_MGMT_SE<se>: 16 CU bits per shader array"""
  def wgps(se:int) -> list[int]:
    mask = (cu_masks or {}).get(se, 0xffffffff)
    return [cu for cu in CUS if (mask >> (16 * (cu >> 3) + 2 * (cu & 7))) & 3]
  ses = [se for se in ((first_se + i) % n_se for i in range(n_se)) if wgps(se)]
  if not ses: raise RuntimeError("sqtt model: every CU is masked off")
  waves: list[Wave] = []
  per_se, per_wgp, per_simd = [0] * n_se, dict[tuple[int, int], int](), dict[tuple[int, int, int], int]()
  for wg in range(len(paths) // n_waves):
    se = ses[wg % len(ses)]
    cu = wgps(se)[per_se[se] % len(wgps(se))]
    k, per_se[se], per_wgp[(se, cu)] = per_se[se], per_se[se] + 1, per_wgp.get((se, cu), -1) + 1
    for j in range(n_waves):
      simd = 2 * (j % 2) + per_wgp[(se, cu)] % 2
      slot = per_simd.get((se, cu, simd), 0)
      per_simd[(se, cu, simd)] = slot + 1
      waves.append(Wave(len(waves), wg, se, cu, simd, slot % SLOTS, start + k * t.wave_launch + j, paths[wg * n_waves + j]))
  return waves

# ═══════════════════════════════════════════════════════════════════════════════
# SQTT OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

# packets in one cycle are written in this order
_ORDER = {WAVESTART: 0, IMMEDIATE: 1, IMMEDIATE_MASK: 1, VALUINST: 1, INST: 1, ALUEXEC: 2, VMEMEXEC: 3, WAVEEND: 4}

Dispatch = tuple[dict[int, Inst], list[Wave]]  # (program by pc, simulated waves)

def sqtt_packets(dispatches:list[Dispatch], se:int, simd:int=0, itrace:bool=True) -> list[PacketType]:
  """the SQTT packets shader engine se writes for simulated dispatches. Wave tokens come from every WGP, instruction tokens from one SIMD of
  WGP 0 when itrace is set, plus OTHER_ INST tokens for the memory instructions of its other SIMDs"""
  ev: list[tuple[int, int, int, type[PacketType], dict]] = []
  def add(time:int, cls:type[PacketType], **fields): ev.append((time, _ORDER[cls], len(ev), cls, fields))
  imm: dict[int, int] = {}
  alu: dict[int, set[str]] = {}
  for insts, waves in dispatches:
    for w in (w for w in waves if w.se == se):
      add(w.start, WAVESTART, sa=w.cu >> 3, wgp=w.cu & 7, simd=w.simd, wave=w.slot)
      add(w.end, WAVEEND, sa=w.cu >> 3, wgp=w.cu & 7, simd=w.simd, wave=w.slot)
      if not itrace or w.cu != 0: continue
      path = w.path or []
      for i, (pc, t) in enumerate(zip(path, w.issue)):
        if t < 0 or (op:=_classify(insts[pc])).packet is None: continue
        if w.simd != simd:
          if (other:=op.other) is not None: add(t, INST, wave=w.slot, op=other)
        elif op.packet == "IMMEDIATE": imm[t] = imm.get(t, 0) | (1 << w.slot)
        elif op.packet == "VALUINST": add(t, VALUINST, wave=w.slot)
        elif isinstance(op.packet, InstOp):
          taken = i + 1 < len(path) and path[i + 1] != pc + insts[pc].size()
          add(t, INST, wave=w.slot, op=InstOp.JUMP_NO if op.packet is InstOp.JUMP and not taken else op.packet)
      if w.simd == simd:
        for t, unit in w.alu: alu.setdefault(t, set()).add(unit)
      for t, unit in w.mem: add(t, VMEMEXEC, src=MemSrc[unit if w.simd == simd else f"{unit}_ALT"])
  for t, mask in imm.items():
    if mask & (mask - 1): add(t, IMMEDIATE_MASK, mask=mask)
    else: add(t, IMMEDIATE, wave=mask.bit_length() - 1)
  for t, units in alu.items(): add(t, ALUEXEC, src=AluSrc.VALU_SALU if len(units) == 2 else AluSrc[next(iter(units))])
  ev.sort(key=lambda e: e[:3])
  # the LAYOUT_HEADER of every stored gfx1100 capture, with the traced SIMD
  header = LAYOUT_HEADER.from_raw(0x68900191 | (simd << 13))
  return [header] + timed_packets((t, cls, f) for t, _, _, cls, f in ev)

def sqtt_blob(dispatches:list[Dispatch], se:int, simd:int=0, itrace:bool=True) -> bytes:
  return encode(sqtt_packets(dispatches, se, simd, itrace))
