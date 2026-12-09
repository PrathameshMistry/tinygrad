#!/usr/bin/env python3
"""SQTT traces of the mock gfx1100, end to end: run with DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2.

Every check here is structural (the trace decodes, maps to the program the waves ran, AMD's decoder reads it the same way) so it holds for a
real RDNA3 GPU too. Timing accuracy against hardware is test_sqtt_model.py's TestReplayHardware."""
import unittest
import numpy as np
from tinygrad import Device, Tensor, Context
from tinygrad.device import ProfileProgramEvent
from tinygrad.helpers import DEV
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.runtime.ops_amd import ProfileSQTTEvent
from tinygrad.renderer.amd.dsl import s, v
from tinygrad.renderer.amd.sqtt import (decode, map_insts, LAYOUT_HEADER, WAVESTART, WAVEEND, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK,
                                        VMEMEXEC, InstOp, MemSrc)
from test.amd.test_sqtt_profiler import save_sqtt, custom_asm
from test.amd.test_sqttmap import needs_rocprof

def traces(data:list) -> tuple[dict, list]:
  return {e.tag: e for e in data if isinstance(e, ProfileProgramEvent)}, [e for e in data if isinstance(e, ProfileSQTTEvent)]

def run_asm_kernel(insts:list, threads:int, lds:int=0, groups:int=1) -> list:
  def grid_asm(A:UOp) -> UOp:  # custom_asm with a workgroup count
    if groups == 1: return custom_asm(A, insts, threads, lds)
    buf = UOp.placeholder((lds,), dtypes.uint8, addrspace=AddrSpace.LOCAL) if lds else None
    sink = UOp.sink(A, buf, UOp.special(threads, "lidx0"), UOp.special(groups, "gidx0"), arg=KernelInfo("asm"))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=tuple([UOp.native(x).call() for x in insts]))))
  with save_sqtt() as data:
    Tensor.empty(1).custom_kernel(fxn=grid_asm)[0].realize()
  return data

@unittest.skipUnless(Device.DEFAULT == "AMD", "only runs on AMD")
class TestSQTTEmu(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    if not Device[Device.DEFAULT].sqtt_enabled: raise unittest.SkipTest("device must be in SQTT profiling mode")
    if not (arch:=Device[Device.DEFAULT].arch).startswith("gfx11"): raise unittest.SkipTest(f"the SQTT model is gfx1100 only, not {arch}")
    from tinygrad.runtime.autogen.amd.rdna3 import ins
    cls.isa = ins

  def test_results_unchanged(self):
    a = np.arange(1000, dtype=np.float32)
    with save_sqtt():
      out = ((Tensor(a) + 1) * 2).numpy()
    np.testing.assert_equal(out, (a + 1) * 2)

  def test_trace_structure(self):
    isa = self.isa
    data = run_asm_kernel([isa.v_mov_b32_e32(v[1], 1), isa.s_endpgm()], 32 * 4, groups=8)
    _, evs = traces(data)
    self.assertGreater(len(evs), 0)
    starts = 0
    for e in evs:
      with self.subTest(se=e.se):
        pk = list(decode(e.blob))
        self.assertIsInstance(pk[0], LAYOUT_HEADER)
        self.assertEqual([p._time for p in pk], sorted(p._time for p in pk))
        ws, we = [p for p in pk if isinstance(p, WAVESTART)], [p for p in pk if isinstance(p, WAVEEND)]
        self.assertEqual(len(ws), len(we))
        for st in ws: self.assertTrue(any(en._time > st._time and (en.cu, en.simd, en.wave) == (st.cu, st.simd, st.wave) for en in we))
        if not e.itrace: self.assertFalse(any(isinstance(p, (INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK)) for p in pk))
        starts += len(ws)
    if DEV.interface.startswith("MOCK"): self.assertEqual(starts, 8 * 4)  # every wave of the kernel, real hardware may drop tokens

  def test_instruction_paths(self):
    """each traced wave of an LDS + barrier kernel maps to the program in order, s_delay_alu and s_endpgm have no token"""
    isa = self.isa
    prog = [isa.v_lshlrev_b32_e32(v[1], 2, v[0]), isa.ds_store_b32(v[1], v[0]), isa.s_waitcnt(simm16=0xfc07), isa.s_barrier(),
            isa.v_add_nc_u32_e32(v[2], 4, v[1]), isa.s_delay_alu(simm16=1), isa.v_and_b32_e32(v[2], 0x1ff, v[2]), isa.ds_load_b32(v[3], v[2]),
            isa.s_waitcnt(simm16=0xfc07), isa.v_add_nc_u32_e32(v[3], 1, v[3]), isa.s_endpgm()]
    data = run_asm_kernel(prog, 32 * 4, 1024)
    prgs, evs = traces(data)
    expected = [str(i) for i in prog if i.op_name not in ("S_DELAY_ALU", "S_ENDPGM")]
    waves = 0
    for e in (e for e in evs if e.itrace):
      per_wave: dict[int, list[str]] = {}
      for p, info in map_insts(e.blob, prgs[e.kern].lib, Device[Device.DEFAULT].arch):
        if info is not None: per_wave.setdefault(info.wave, []).append(str(info.inst))
      for w, got in per_wave.items():
        with self.subTest(se=e.se, wave=w): self.assertEqual(got, expected)
      waves += len(per_wave)
      if per_wave: self.assertTrue(any(isinstance(p, VMEMEXEC) and p.src in (MemSrc.LDS, MemSrc.LDS_ALT) for p in decode(e.blob)))
    self.assertGreater(waves, 0, "no wave landed on a traced SIMD")

  def test_loop_branches(self):
    isa = self.isa
    prog = [isa.s_mov_b32(s[0], 3), isa.s_sub_u32(s[0], s[0], 1), isa.s_cmp_lg_u32(s[0], 0), isa.s_cbranch_scc1(simm16=-3), isa.s_endpgm()]
    prgs, evs = traces(run_asm_kernel(prog, 32))
    jumps = [p.op for e in evs if e.itrace for p in decode(e.blob) if isinstance(p, INST) and p.op in (InstOp.JUMP, InstOp.JUMP_NO)]
    self.assertEqual(jumps, [InstOp.JUMP, InstOp.JUMP, InstOp.JUMP_NO])

  def test_immediate_mask(self):
    """test_sqtt_profiler.test_immediate_mask, which needs a GPU: two waves on SIMD 0 leave the barrier together, one IMMEDIATE_MASK"""
    isa = self.isa
    insts = [isa.s_barrier(), isa.s_delay_alu(1), isa.s_nop(0), isa.s_endpgm()]
    prgs, evs = traces(run_asm_kernel(insts, 32 * 4))
    masked = [info.inst for e in evs if e.itrace for p, info in map_insts(e.blob, prgs[e.kern].lib, Device[Device.DEFAULT].arch)
              if isinstance(p, IMMEDIATE_MASK)]
    self.assertEqual(masked, [isa.s_nop(0), isa.s_nop(0)])

  def test_limit_se(self):
    """SQTT_LIMIT_SE=1 masks every CU but the first one of shader engine 0, so every wave runs on the traced WGP"""
    a = Tensor(np.arange(256, dtype=np.float32)).realize()
    with Context(SQTT_LIMIT_SE=1), save_sqtt() as data:
      (a + 1).realize()
    _, evs = traces(data)
    starts = [(e.se, p.cu) for e in evs for p in decode(e.blob) if isinstance(p, WAVESTART)]
    self.assertEqual(set(starts), {(0, 0)})

  @needs_rocprof
  def test_rocprof_reads_the_same_times(self):
    """AMD's rocprof-trace-decoder and tinygrad's decoder agree on every instruction time and on the wave lifetimes"""
    from test.amd.test_sqtt_examples import run_rocprof_decoder
    a = Tensor(np.arange(512, dtype=np.float32)).realize()
    with save_sqtt() as data:
      ((a + 1) * a).realize()
    prgs, evs = traces(data)
    checked = 0
    for e in (e for e in evs if e.itrace):
      pk = list(decode(e.blob))
      if not any(isinstance(p, WAVESTART) and p.cu == 0 for p in pk): continue
      occupancy, wave_insts = run_rocprof_decoder([e.blob], prgs[e.kern].lib, Device[Device.DEFAULT].arch)
      ours = sorted(p._time for p, i in map_insts(e.blob, prgs[e.kern].lib, Device[Device.DEFAULT].arch)
                    if i is not None and isinstance(p, (INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK)) for _ in range(1))
      self.assertEqual(ours, sorted(t + stall for insts in wave_insts for t, stall in insts[:-1]))
      self.assertEqual(sum(1 for o in occupancy if o[4]), sum(isinstance(p, WAVESTART) for p in pk))
      checked += 1
    self.assertGreater(checked, 0)

if __name__ == "__main__":
  unittest.main()
