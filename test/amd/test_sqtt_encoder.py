#!/usr/bin/env python3
"""SQTT encoder: make_packet, encode and timed_packets must be the exact inverse of decode."""
import pickle, unittest
from pathlib import Path
import tinygrad
from tinygrad.renderer.amd.sqtt import (decode, encode, make_packet, timed_packets, PACKET_TYPES_RDNA3, InstOp, AluSrc, MemSrc, LAYOUT_HEADER,
                                        NOP, TS_DELTA_SHORT, TS_DELTA_OR_MARK, INST, VALUINST, IMMEDIATE, IMMEDIATE_MASK, WAVESTART, WAVEEND,
                                        ALUEXEC, VMEMEXEC, WAVERDY)

EXAMPLES_DIR = Path(tinygrad.__file__).parent.parent / "extra/sqtt/examples"

def nibbles(blob:bytes, n:int) -> bytes: return bytes((blob[i // 2] >> (4 * (i & 1))) & 0xF for i in range(n))
def fields(p) -> dict: return {k: getattr(p, k) for k in p._fields if k not in ("encoding", "delta") and not k.startswith("_")}

class TestSQTTEncodeHardware(unittest.TestCase):
  def test_roundtrip_every_stored_capture(self):
    """re-encoding the decoded packets gives back the hardware stream, nibble for nibble, for RDNA3, RDNA4 and CDNA captures"""
    blobs = 0
    for arch in ("gfx1100", "gfx1200", "gfx950"):
      for path in sorted((EXAMPLES_DIR / arch).glob("*.pkl")):
        with open(path, "rb") as f: data = pickle.load(f)
        for i, e in enumerate(x for x in data if type(x).__name__ == "ProfileSQTTEvent"):
          with self.subTest(example=path.stem, arch=arch, event=i):
            pk = list(decode(e.blob))
            n = sum(p._size_nibbles for p in pk)
            self.assertEqual(nibbles(encode(pk), n), nibbles(e.blob, n))
            blobs += 1
    self.assertGreater(blobs, 300, "stored captures missing")

  def test_timed_reencode_keeps_every_time(self):
    """dropping the hardware timestamp packets and rebuilding them with timed_packets keeps every packet's time (RDNA3)"""
    for path in sorted((EXAMPLES_DIR / "gfx1100").glob("*.pkl")):
      with open(path, "rb") as f: data = pickle.load(f)
      for i, e in enumerate(x for x in data if type(x).__name__ == "ProfileSQTTEvent"):
        with self.subTest(example=path.stem, event=i):
          keep = [p for p in decode(e.blob) if not isinstance(p, NOP) and not type(p).__name__.startswith("TS_")]
          events = [(p._time, type(p), fields(p)) for p in keep]
          out = [p for p in decode(encode(timed_packets(events))) if not isinstance(p, NOP) and not type(p).__name__.startswith("TS_")]
          self.assertEqual([(type(p), p._time, fields(p)) for p in out], [(c, t, f) for t, c, f in events])

class TestSQTTEncodeSynthetic(unittest.TestCase):
  def test_every_rdna3_packet_type(self):
    samples = {INST: dict(wave=5, op=InstOp.LDS_RD), VALUINST: dict(wave=3), IMMEDIATE: dict(wave=7), IMMEDIATE_MASK: dict(mask=0b1010),
               WAVESTART: dict(sa=1, simd=2, wgp=3, wave=9), WAVEEND: dict(sa=0, simd=3, wgp=1, wave=15), ALUEXEC: dict(src=AluSrc.VALU_SALU),
               VMEMEXEC: dict(src=MemSrc.LDS_ALT), WAVERDY: dict(mask=0xff)}
    for cls in PACKET_TYPES_RDNA3.values():
      if cls is NOP: continue
      with self.subTest(packet=cls.__name__):
        p = make_packet(cls, **samples.get(cls, {}))
        out = list(decode(encode([LAYOUT_HEADER.from_raw(0x68900191), p])))
        self.assertIs(type(out[1]), cls)
        self.assertEqual(fields(out[1]), fields(p))

  def test_make_packet_rejects_bad_fields(self):
    with self.assertRaises(TypeError): make_packet(INST, no_such_field=1)
    with self.assertRaises(TypeError): make_packet(INST, encoding=0)
    with self.assertRaises(RuntimeError): make_packet(VALUINST, wave=32)  # 5 bit field

  def test_gaps_use_the_smallest_packet(self):
    header = LAYOUT_HEADER.from_raw(0x68900191)
    for gap in [0, 1, 3, 4, 7, 8, 19, 20, 21, 1000, 1 << 30]:
      with self.subTest(gap=gap):
        pk = timed_packets([(100, VALUINST, dict(wave=1)), (100 + gap, VALUINST, dict(wave=2))])
        kinds = [type(p) for p in pk]
        if gap <= 7: self.assertEqual(kinds, [TS_DELTA_OR_MARK, VALUINST, VALUINST])  # VALUINST holds up to 7 cycles
        elif gap <= 19: self.assertEqual(kinds, [TS_DELTA_OR_MARK, VALUINST, TS_DELTA_SHORT, VALUINST])
        else: self.assertEqual(kinds, [TS_DELTA_OR_MARK, VALUINST, TS_DELTA_OR_MARK, VALUINST])
        out = [p for p in decode(encode([header] + pk)) if isinstance(p, VALUINST)]
        self.assertEqual([(p._time, p.wave) for p in out], [(100, 1), (100 + gap, 2)])

  def test_packets_without_delta(self):
    # a gap in front of a packet without a delta field always needs a timestamp packet, even a 1 cycle gap
    pk = timed_packets([(0, VALUINST, {}), (1, LAYOUT_HEADER, dict(layout=3))])
    self.assertEqual([type(p) for p in pk], [VALUINST, TS_DELTA_OR_MARK, LAYOUT_HEADER])

  def test_unsorted_events_raise(self):
    with self.assertRaises(ValueError): timed_packets([(10, VALUINST, {}), (9, VALUINST, {})])

  def test_padding(self):
    for n in range(40):
      with self.subTest(packets=n):
        blob = encode([make_packet(VALUINST, wave=1)] * n)
        self.assertEqual(len(blob) % 32, 0)
        self.assertEqual(nibbles(blob, len(blob) * 2)[3 * n:3 * n + 16], bytes(16))  # decode needs 16 nibbles after the last packet
        self.assertEqual(sum(isinstance(p, VALUINST) for p in decode(blob)), n)

if __name__ == "__main__":
  unittest.main()
