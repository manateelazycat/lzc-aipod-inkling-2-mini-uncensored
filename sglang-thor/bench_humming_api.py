#!/usr/bin/env python3
"""20-second Thor check:
1. Inspect humming Python API (no vLLM needed!) and benchmark NVFP4 & MXFP8 MoE at T=4, 8, 32, 64
2. Benchmark SMEM-cached 1-pass _resnorm_kernel vs stock pfuse _resnorm_kernel at T=8192 (46 layers!)
"""
import inspect, time, torch, triton, triton.language as tl
from triton.language.extra import libdevice
import humming
import humming.ops as hops
import humming.kernel as hkern
import humming.dtypes as hdtypes

print("=== 1. humming API ===", flush=True)
print("humming.ops:", dir(hops), flush=True)
print("humming.kernel:", dir(hkern), flush=True)
print("humming.dtypes:", [x for x in dir(hdtypes) if not x.startswith("_")], flush=True)
if hasattr(hops, "humming_forward") or hasattr(hops, "gemm"):
    for fn in dir(hops):
        if not fn.startswith("_"):
            obj = getattr(hops, fn)
            if callable(obj):
                try: print(f"  ops.{fn}{inspect.signature(obj)}", flush=True)
                except Exception: pass
import humming.utils as hutils
print("humming.utils:", [x for x in dir(hutils) if not x.startswith("_")], flush=True)
import humming.config as hcfg
print("humming.config:", [x for x in dir(hcfg) if not x.startswith("_")], flush=True)
import humming.tune as htune
print("humming.tune:", [x for x in dir(htune) if not x.startswith("_")], flush=True)
import os, glob
pkg_dir = os.path.dirname(humming.__file__)
for p in sorted(glob.glob(pkg_dir + "/**/*.py", recursive=True)):
    print("  file:", os.path.relpath(p, pkg_dir), flush=True)
