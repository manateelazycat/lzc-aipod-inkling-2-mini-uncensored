#!/usr/bin/env python3
"""Prototype BF16-scaled epilogue for inkling2_cute_grouped_nvfp4 on Thor sm_110a:
1. Inspect exact tTR_rAcc shape/layout when c_dtype=BFloat16
2. Test scaled BF16 epilogue bit-exactness against FP32 + row_scale -> BF16
3. Measure full NVFP4 MoE layer speedup (w13 + swiglu_q2 + w2 + partial) at T=4, 8, 64, 8192!
"""
import inspect, time, torch, cutlass, cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
from cutlass.utils import blackwell_helpers as sm100_utils

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

# Check epi_tile & tTR_rAcc shape for BFloat16 on sm_100
g = nvfp4_mod._RoutedSwapGemm(E, N, K, "sm_100")
# Print lines 1340..1395 and 1445..1475 of inkling2_cute_grouped_nvfp4.py + __call__ of Sm100BlockScaledPersistentDenseGemmKernel
ls = inspect.getsource(nvfp4_mod).splitlines()
print("=== SharedStorage & epilog setup (lines 480..540) ===", flush=True)
for i in range(479, 540): print(f"  {i+1}: {ls[i]}", flush=True)
print("=== __call__ signature of Sm100BlockScaledPersistentDenseGemmKernel (lines 540..610) ===", flush=True)
for i in range(540, 610): print(f"  {i+1}: {ls[i]}", flush=True)
print("=== SharedStorage struct (lines 650..720) ===", flush=True)
for i in range(650, 720): print(f"  {i+1}: {ls[i]}", flush=True)
print("=== epilog setup (lines 1340..1390) ===", flush=True)
for i in range(1340, 1390): print(f"  {i+1}: {ls[i]}", flush=True)
