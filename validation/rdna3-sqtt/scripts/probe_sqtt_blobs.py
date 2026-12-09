#!/usr/bin/env python3
"""Case 2 evidence: what the mock gfx1100 writes into each shader engine's SQTT buffer for one small kernel.
Run in a tinygrad tree with DEV=MOCKKFD+AMD SQTT_BUFFER_SIZE=16 VIZ=-2. With --expect-trace it fails unless a traced shader engine
holds instruction tokens (the patched tree), without it it only reports (the pristine tree writes empty buffers)."""
import sys
from collections import Counter
import numpy as np
from tinygrad import Tensor, Device
from tinygrad.device import Compiled
from tinygrad.runtime.ops_amd import ProfileSQTTEvent
from tinygrad.renderer.amd.sqtt import decode

dev = Device[Device.DEFAULT]
print(f"device {dev.device} arch {dev.arch} sqtt_enabled {dev.sqtt_enabled}")
a = Tensor(np.arange(256, dtype=np.float32)).realize()
dev.synchronize()
start = len(Compiled.profile_events)
out = ((a + 1) * 2).numpy()
dev.synchronize()
dev._at_profile_finalize()
assert (out == (np.arange(256, dtype=np.float32) + 1) * 2).all(), "wrong result"
instruction_tokens = 0
for e in Compiled.profile_events[start:]:
  if not isinstance(e, ProfileSQTTEvent): continue
  kinds = Counter(type(p).__name__ for p in decode(e.blob))
  n = sum(kinds[k] for k in ("INST", "VALUINST", "IMMEDIATE", "IMMEDIATE_MASK"))
  instruction_tokens += n if e.itrace else 0
  print(f"SE {e.se} itrace {e.itrace!s:5} {len(e.blob):6} bytes  {sum(kinds.values()):4} packets  waves {kinds['WAVESTART']}  instruction tokens {n}")
if "--expect-trace" in sys.argv and instruction_tokens == 0: sys.exit("no instruction token in any traced shader engine")
