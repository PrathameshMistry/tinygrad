#!/usr/bin/env python3
"""gfx1100 SQTT timing model (test/mockgpu/amd/sqtt_model.py): unit rules, emulator path recording, and replay against stored hardware captures.

The replay thresholds below are the accuracy measured when the model was written. They guard against regressions; they are not an agreed
cycle tolerance for the bounty, see test/mockgpu/amd/sqtt_replay.py for the measurement boundary."""
import ctypes, pickle, unittest
from pathlib import Path
import tinygrad
from tinygrad.helpers import Context
from tinygrad.renderer.amd.dsl import s, v
from tinygrad.renderer.amd.sqtt import (decode, map_insts, InstOp, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK, WAVESTART, WAVEEND,
                                        LAYOUT_HEADER)
from tinygrad.runtime.autogen.amd.rdna3 import ins as isa
from test.mockgpu.amd.sqtt_model import Wave, GFX1100, simulate, dispatch, sqtt_blob, _classify, SLOTS
from test.mockgpu.amd.sqtt_replay import replay_file

EXAMPLES_DIR = Path(tinygrad.__file__).parent.parent / "extra/sqtt/examples/gfx1100"

def program(*insts) -> dict:
  out, pc = {}, 0
  for i in insts:
    out[pc] = i
    pc += i.size()
  return out

def run(insts:dict, n:int=1, simd=lambda i: 0, wg=lambda i: 0) -> list[Wave]:
  return simulate(insts, [Wave(i, wg(i), 0, 0, simd(i), i, 0, list(insts)) for i in range(n)])

class TestClassifyMatchesHardware(unittest.TestCase):
  def test_packet_kinds(self):
    """every instruction the hardware traced gets the packet kind the hardware emitted for it"""
    checked = 0
    for path in sorted(EXAMPLES_DIR.glob("*.pkl")):
      with open(path, "rb") as f: data = pickle.load(f)
      libs = {e.tag: e.lib for e in data if type(e).__name__ == "ProfileProgramEvent"}
      for e in (e for e in data if type(e).__name__ == "ProfileSQTTEvent" and e.itrace):
        try: mapped = list(map_insts(e.blob, libs[e.kern], "gfx1100"))
        except KeyError: continue  # profile_call: the wave runs on CU 3, map_insts only follows CU 0
        for p, info in mapped:
          if info is None: continue
          hw = "IMMEDIATE" if isinstance(p, (IMMEDIATE, IMMEDIATE_MASK)) else "VALUINST" if isinstance(p, VALUINST) else p.op
          model = _classify(info.inst).packet
          with self.subTest(example=path.stem, inst=str(info.inst)):
            self.assertEqual(InstOp.JUMP if hw is InstOp.JUMP_NO else hw, model)
          checked += 1
    self.assertGreater(checked, 1000)

class TestModelRules(unittest.TestCase):
  def test_delay_alu_valu_dep(self):
    for delay, gap in [(None, 1), (1, GFX1100.valu_dep)]:  # VALU_DEP_1
      insts = program(isa.v_mov_b32_e32(v[0], 1), *([isa.s_delay_alu(simm16=delay)] if delay else []), isa.v_add_nc_u32_e32(v[1], v[0], v[0]),
                      isa.s_endpgm())
      w = run(insts)[0]
      self.assertEqual(w.issue[-2] - w.issue[0], gap)

  def test_delay_alu_salu_cycle(self):
    insts = program(isa.s_mov_b32(s[0], 1), isa.s_delay_alu(simm16=9), isa.s_add_u32(s[1], s[0], 1), isa.s_endpgm())  # SALU_CYCLE_1
    w = run(insts)[0]
    self.assertEqual(w.issue[2] - w.issue[0], 2)

  def test_delay_alu_skip(self):
    # instid0 VALU_DEP_1 on the next instruction, instid1 VALU_DEP_1 on the one after it (InstSkip NEXT): simm16 = 1 | 1 << 4 | 1 << 7
    insts = program(isa.v_mov_b32_e32(v[0], 1), isa.s_delay_alu(simm16=0x91), isa.v_add_nc_u32_e32(v[1], v[0], v[0]),
                    isa.v_add_nc_u32_e32(v[2], v[1], v[1]), isa.s_endpgm())
    w = run(insts)[0]
    self.assertEqual([w.issue[2] - w.issue[0], w.issue[3] - w.issue[2]], [GFX1100.valu_dep, GFX1100.valu_dep])

  def test_valu_port_is_per_simd(self):
    insts = program(*[isa.v_mov_b32_e32(v[i], i) for i in range(4)], isa.s_endpgm())
    same = run(insts, 2)
    self.assertEqual(sorted(same[0].issue[:4] + same[1].issue[:4]), list(range(same[0].issue[0], same[0].issue[0] + 8)))
    apart = run(insts, 2, simd=lambda i: 2 * i)
    self.assertEqual(apart[0].issue, apart[1].issue)

  def test_immediates_of_two_waves_merge(self):
    insts = program(isa.s_nop(0), isa.s_endpgm())
    waves = run(insts, 2)
    pk = [p for p in decode(sqtt_blob([(insts, waves)], se=0)) if isinstance(p, (IMMEDIATE, IMMEDIATE_MASK))]
    self.assertEqual([(type(p), p.mask) for p in pk], [(IMMEDIATE_MASK, 0b11)])

  def test_barrier_releases_the_workgroup_together(self):
    # wave 0 runs a dependent VALU chain before the barrier, the two other waves of its workgroup go straight to it
    chain = [x for _ in range(6) for x in (isa.s_delay_alu(simm16=1), isa.v_add_nc_u32_e32(v[0], v[0], v[0]))]
    insts = program(isa.v_mov_b32_e32(v[0], 1), *chain, isa.s_barrier(), isa.s_nop(0), isa.s_endpgm())
    pcs = list(insts)
    waves = simulate(insts, [Wave(0, 0, 0, 0, 0, 0, 0, pcs), Wave(1, 0, 0, 0, 2, 0, 0, pcs[-3:]), Wave(2, 0, 0, 0, 2, 1, 0, pcs[-3:])])
    arrivals = [w.issue[-3] for w in waves]
    self.assertEqual(max(arrivals), arrivals[0])
    self.assertEqual({w.issue[-2] for w in waves}, {arrivals[0] + GFX1100.barrier})

  def test_barrier_that_cannot_complete_raises(self):
    # both waves of the workgroup want the same (simd, slot): the second never launches, so the first waits on the barrier forever
    insts = program(isa.s_barrier(), isa.s_endpgm())
    with self.assertRaisesRegex(RuntimeError, "barrier"):
      simulate(insts, [Wave(0, 0, 0, 0, 0, 0, 0, list(insts)), Wave(1, 0, 0, 0, 0, 0, 0, list(insts))])

  def test_lds_store_wait(self):
    insts = program(isa.ds_store_b32(v[0], v[1]), isa.s_waitcnt(simm16=0xfc07), isa.s_endpgm())  # lgkmcnt(0)
    w = run(insts)[0]
    self.assertEqual(w.issue[1] - w.issue[0], GFX1100.lds_issue_exec + GFX1100.lds_store)
    self.assertEqual(w.mem, [(w.issue[0] + GFX1100.lds_issue_exec, "LDS")])

  def test_memory_op_waits_for_valu(self):
    insts = program(isa.v_mov_b32_e32(v[1], 1), isa.ds_store_b32(v[0], v[1]), isa.s_endpgm())
    w = run(insts)[0]
    self.assertEqual(w.issue[1] - w.issue[0], GFX1100.valu_exec + GFX1100.mem_after_valu)

  def test_branch_packets(self):
    # a 3 iteration scalar loop: JUMP twice, JUMP_NO once
    insts = program(isa.s_mov_b32(s[0], 3), isa.s_sub_u32(s[0], s[0], 1), isa.s_cmp_lg_u32(s[0], 0), isa.s_cbranch_scc1(simm16=-3), isa.s_endpgm())
    pcs = list(insts)
    path = pcs[:1] + pcs[1:4] * 3 + pcs[4:]
    waves = simulate(insts, [Wave(0, 0, 0, 0, 0, 0, 0, path)])
    ops = [p.op for p in decode(sqtt_blob([(insts, waves)], se=0)) if isinstance(p, INST) and p.op in (InstOp.JUMP, InstOp.JUMP_NO)]
    self.assertEqual(ops, [InstOp.JUMP, InstOp.JUMP, InstOp.JUMP_NO])

  def test_unrecorded_wave_has_start_and_end_only(self):
    insts = program(isa.s_endpgm())
    w = simulate(insts, [Wave(0, 0, 0, 0, 0, 0, 100, None)])[0]
    pk = list(decode(sqtt_blob([(insts, [w])], se=0)))
    self.assertEqual([type(p) for p in pk if not type(p).__name__.startswith(("TS_", "NOP"))], [LAYOUT_HEADER, WAVESTART, WAVEEND])
    self.assertGreater(w.end, w.start)

class TestDispatch(unittest.TestCase):
  def test_round_robin(self):
    waves = dispatch([[0]] * 12, 1, n_se=6, start=0, first_se=1)
    self.assertEqual([w.se for w in waves], [1, 2, 3, 4, 5, 0] * 2)
    self.assertEqual([w.cu for w in waves], [0] * 6 + [1] * 6)

  def test_workgroup_waves_alternate_cus(self):
    waves = dispatch([[0]] * 8, 4, n_se=6, start=0)  # two 4 wave workgroups, the second lands on another shader engine
    self.assertEqual([(w.simd, w.slot) for w in waves[:4]], [(0, 0), (2, 0), (0, 1), (2, 1)])
    self.assertEqual([w.start for w in waves[:4]], [0, 1, 2, 3])

  def test_cu_mask(self):
    masks = {se: 0 for se in range(6)} | {3: 1 << (2 * 2)}  # only CU 4 of shader engine 3, that is WGP 2
    waves = dispatch([[0]] * 5, 1, n_se=6, start=0, cu_masks=masks)
    self.assertEqual({(w.se, w.cu) for w in waves}, {(3, 2)})
    with self.assertRaises(RuntimeError): dispatch([[0]], 1, n_se=6, start=0, cu_masks={se: 0 for se in range(6)})

  def test_slots_are_reused_after_the_wave_ends(self):
    insts = program(isa.v_mov_b32_e32(v[0], 1), isa.s_endpgm())
    n = 2 * SLOTS + 3
    waves = simulate(insts, dispatch([list(insts)] * n, 1, n_se=1, start=0, cu_masks={0: 1}))  # one WGP takes every workgroup
    spans: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for w in waves: spans.setdefault((w.simd, w.slot), []).append((w.start, w.end))
    for key, ss in spans.items():
      for (s0, e0), (s1, _) in zip(ss, ss[1:]): self.assertGreater(s1, e0, f"slot {key} reused while busy")

class TestEmulatorPaths(unittest.TestCase):
  def _kernel(self, insts):
    code = b"".join(i.to_bytes() for i in insts)
    return (ctypes.c_char * len(code)).from_buffer_copy(code), len(code)

  def test_loop_path(self):
    from test.mockgpu.amd.emu import run_asm
    prog = [isa.s_mov_b32(s[0], 3), isa.s_sub_u32(s[0], s[0], 1), isa.s_cmp_lg_u32(s[0], 0), isa.s_cbranch_scc1(simm16=-3),
            isa.v_mov_b32_e32(v[1], 0), isa.s_endpgm()]
    kernel, size = self._kernel(prog)
    paths: list = []
    self.assertEqual(run_asm(ctypes.addressof(kernel), size, 2, 1, 1, 64, 1, 1, 0, arch="rdna3", paths=paths), 0)
    self.assertEqual(paths, [[0, 4, 8, 12, 4, 8, 12, 4, 8, 12, 16, 20]] * 4)  # 2 workgroups of 2 waves
    self.assertEqual(run_asm(ctypes.addressof(kernel), size, 2, 1, 1, 64, 1, 1, 0, arch="rdna3"), 0)  # no recording without paths

  def test_lane_dependent_path(self):
    from test.mockgpu.amd.emu import run_asm
    # waves whose lanes all fail the compare skip the store: v_cmpx_gt_u32(32 > tid) keeps lanes of wave 0 only
    prog = [isa.v_cmpx_gt_u32_e32(32, v[0]), isa.s_cbranch_execz(simm16=1), isa.v_mov_b32_e32(v[1], 1), isa.s_endpgm()]
    kernel, size = self._kernel(prog)
    paths: list = []
    run_asm(ctypes.addressof(kernel), size, 1, 1, 1, 64, 1, 1, 0, arch="rdna3", paths=paths)
    self.assertEqual(paths, [[0, 4, 8, 12], [0, 4, 12]])

  def test_long_path_is_dropped(self):
    from test.mockgpu.amd.emu import run_asm
    prog = [isa.s_mov_b32(s[0], 3), isa.s_sub_u32(s[0], s[0], 1), isa.s_cmp_lg_u32(s[0], 0), isa.s_cbranch_scc1(simm16=-3), isa.s_endpgm()]
    kernel, size = self._kernel(prog)
    paths: list = []
    with Context(SQTT_EMU_MAX_BLOCKS=3):
      run_asm(ctypes.addressof(kernel), size, 1, 1, 1, 32, 1, 1, 0, arch="rdna3", paths=paths)
    self.assertEqual(paths, [None])
    paths = []
    with Context(SQTT_EMU_TRACE_MB=0):  # no memory budget: one word per wave, the count, so every path is dropped
      run_asm(ctypes.addressof(kernel), size, 1, 1, 1, 32, 1, 1, 0, arch="rdna3", paths=paths)
    self.assertEqual(paths, [None])

class TestMockTraceBuffer(unittest.TestCase):
  """the mock GPU's side of THREAD_TRACE_FINISH: what lands in the trace buffer"""
  def setUp(self):
    from test.mockgpu.amd.amdgpu import AMDGPU
    self.gpu = AMDGPU(0)
    self.insts = program(isa.v_mov_b32_e32(v[0], 1), isa.s_endpgm())
    self.gpu.sqtt_pending = [(self.insts, simulate(self.insts, dispatch([list(self.insts)] * 64, 1, n_se=6, start=0)))]
    self.buf = (ctypes.c_uint8 * (1 << 16))()

  def test_disabled_until_enabled(self):
    from test.mockgpu.amd.amdgpu import AMDGPU, regCOMPUTE_THREAD_TRACE_ENABLE
    gpu = AMDGPU(0)
    self.assertFalse(gpu.thread_trace_enabled)
    gpu.regs[regCOMPUTE_THREAD_TRACE_ENABLE] = 1
    self.assertTrue(gpu.thread_trace_enabled)
    gpu.regs[regCOMPUTE_THREAD_TRACE_ENABLE] = 0
    self.assertFalse(gpu.thread_trace_enabled)

  def test_nothing_traced_writes_nothing(self):
    self.gpu.sqtt_pending = []
    self.assertEqual(self.gpu.sqtt_write(0, ctypes.addressof(self.buf), len(self.buf)), 0)

  def test_write(self):
    n = self.gpu.sqtt_write(0, ctypes.addressof(self.buf), len(self.buf))
    self.assertEqual(bytes(self.buf[:n]), sqtt_blob(self.gpu.sqtt_pending, se=0))
    self.assertEqual(sum(isinstance(p, WAVESTART) for p in decode(bytes(self.buf[:n]))), 64 // 6 + 1)  # se 0 gets every 6th workgroup

  def test_full_buffer_keeps_last_32_bytes_free(self):
    n = self.gpu.sqtt_write(0, ctypes.addressof(self.buf), 96)
    self.assertEqual(n, 64)
    self.assertEqual(bytes(self.buf[n:96]), bytes(32))
    self.assertIsInstance(next(decode(bytes(self.buf[:n]))), LAYOUT_HEADER)

class TestReplayHardware(unittest.TestCase):
  """the model against stored gfx1100 hardware captures, off-chip events pinned (see sqtt_replay.py)"""
  # capture -> (free-running exact, one-step exact, one-step |err|<=1, max free-running |err|) as measured, in %
  expected = {
    "profile_sync_run_0": (37.5, 66.6, 87.5, 5), "profile_sync_run_1": (37.5, 66.6, 87.5, 5),
    "profile_gemm_run_0": (31.4, 90.3, 95.5, 32), "profile_gemm_run_1": (31.4, 89.9, 95.1, 33),
    "profile_plus_run_0": (87.5, 87.5, 100.0, 1), "profile_plus_run_1": (87.5, 87.5, 100.0, 1),
  }
  def test_accuracy(self):
    for name, (free, step, step1, max_err) in self.expected.items():
      scores = replay_file(str(EXAMPLES_DIR / f"{name}.pkl"))
      self.assertTrue(scores, f"{name}: nothing to replay")
      for sc in scores:
        with self.subTest(capture=sc.name):
          self.assertGreater(sc.scored, 0)
          self.assertGreaterEqual(100 * sc.exact / sc.scored, free)
          self.assertGreaterEqual(100 * sc.step_exact / sc.step_scored, step)
          self.assertGreaterEqual(100 * sc.step_within1 / sc.step_scored, step1)
          self.assertLessEqual(sc.max_err, max_err)

  def test_runs_agree(self):
    """the SRAM-only part of a kernel is deterministic on hardware, so two runs must score the same once off-chip events are pinned"""
    for k in ("sync", "plus"):
      a, b = (replay_file(str(EXAMPLES_DIR / f"profile_{k}_run_{r}.pkl")) for r in (0, 1))
      self.assertEqual([(x.scored, x.exact, x.step_exact) for x in a], [(x.scored, x.exact, x.step_exact) for x in b])

if __name__ == "__main__":
  unittest.main()
