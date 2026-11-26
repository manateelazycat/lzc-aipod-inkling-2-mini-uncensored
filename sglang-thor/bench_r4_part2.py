#!/usr/bin/env python3
"""25-second Thor R4 Part 2 microbenchmark:
1. Skewed-routing T=8192 NVFP4: CuTeDSL BF16-scaled vs cuDNN FP4 BF16!
   (Why did R3 8K CuTeDSL take 446.6 ms vs 249 ms uniform?!)
2. Skewed-routing T=8192 MXFP8: Triton BM=128 vs cuDNN MXFP8!
3. Decode T=4, 8, 32, 64: humming_kernels NVFP4 & MXFP8 (installed from wheel) vs R3!
"""
import json, math, time, torch, flashinfer
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()
from inkling_thor import nvfp4_bf16
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
import flashinfer.grouped_mm.core as gm_core

device = torch.device("cuda")
E, H, I = 128, 2304, 1152
flush = torch.empty(40 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

def bench(fn, iters=8, warm=3, cold=False):
    for _ in range(warm):
        if cold: flush.zero_()
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if cold: flush.zero_()
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in zip(ev_s, ev_e))
    return ts[len(ts)//2]

print("=== 1. T=8192 NVFP4: Uniform vs Skewed Routing (CuTeDSL BF16 vs cuDNN FP4 BF16) ===", flush=True)
T = 8192; R = T * 8
w13 = torch.randint(0, 256, (E, 2*I, H // 2), dtype=torch.uint8, device=device)
w13_s = torch.full((E, (2*I) * (H // 16)), 0x38, dtype=torch.uint8, device=device)
w13_s3 = w13_s.view(E, 2*I, H // 16).view(torch.float8_e4m3fn)
w13_amax = torch.ones((E,), dtype=torch.float32, device=device)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
w2_s = torch.full((E, H * (I // 16)), 0x38, dtype=torch.uint8, device=device)
w2_s3 = w2_s.view(E, H, I // 16).view(torch.float8_e4m3fn)
w2_amax = torch.ones((E,), dtype=torch.float32, device=device)
w_denom = torch.tensor([6.0 * 448.0], dtype=torch.float32, device=device)
srows = (R + 127 * E + 127) // 128 * 128
xv1 = torch.randint(0, 256, (R, H // 2), dtype=torch.uint8, device=device)
xs1 = torch.full((srows, H // 16), 0x38, dtype=torch.uint8, device=device)
xv2 = torch.randint(0, 256, (R, I // 2), dtype=torch.uint8, device=device)
xs2 = torch.full((srows, I // 16), 0x38, dtype=torch.uint8, device=device)
xa = torch.ones((R,), dtype=torch.float32, device=device)
o1 = torch.empty((R, 2*I), dtype=torch.bfloat16, device=device)
o2 = torch.empty((R, H), dtype=torch.bfloat16, device=device)

# Uniform vs Skewed (Zipf-like: top experts get 10x more tokens!)
probs_unif = torch.ones(E, device=device) / E
probs_skew = (1.0 / (torch.arange(1, E + 1, device=device).float() ** 0.8))
probs_skew = probs_skew / probs_skew.sum()

for dist_name, probs in (("UNIFORM", probs_unif), ("SKEWED_ZIPF", probs_skew)):
    ids = torch.multinomial(probs, R, replacement=True).to(torch.int32)
    s_ids, _ = torch.sort(ids.to(torch.int16), stable=True)
    counts, offsets, _, _ = compute_grouped_gemm_metadata(s_ids, E, block_size_m=128)
    _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)
    t_c1 = bench(lambda: nvfp4_bf16.routed_swap_matmul_bf16_scaled(xv1, xs1, w13, w13_s, counts, offsets, schedule, xa, w13_amax, w_denom, o1), 6, 2)
    t_c2 = bench(lambda: nvfp4_bf16.routed_swap_matmul_bf16_scaled(xv2, xs2, w2, w2_s, counts, offsets, schedule, xa, w2_amax, w_denom, o2), 6, 2)
    t_d1 = bench(lambda: flashinfer.grouped_mm_fp4(xv1, w13, xs1.view(torch.float8_e4m3fn), w13_s3, offsets, out=o1, out_dtype=torch.bfloat16, block_size=16), 6, 2)
    t_d2 = bench(lambda: flashinfer.grouped_mm_fp4(xv2, w2, xs2.view(torch.float8_e4m3fn), w2_s3, offsets, out=o2, out_dtype=torch.bfloat16, block_size=16), 6, 2)
    print(f"  {dist_name:12s} (max_cnt={counts.max().item():4d}): CuTeDSL={t_c1:.2f}+{t_c2:.2f}={t_c1+t_c2:.2f}ms (x44={(t_c1+t_c2)*44:.0f}ms) | cuDNN={t_d1:.2f}+{t_d2:.2f}={t_d1+t_d2:.2f}ms (x44={(t_d1+t_d2)*44:.0f}ms)", flush=True)

print("\n=== 2. T=8192 MXFP8: Triton BM=128 vs cuDNN MXFP8 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_mxfp8 as mx_mod
w13_mx = torch.randint(0, 127, (E, 2*I, H), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w13_mxs = torch.full((E, 2*I, H // 32), 127, dtype=torch.uint8, device=device)
w2_mx = torch.randint(0, 127, (E, H, I), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w2_mxs = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device=device)
a1_mx = torch.randint(0, 127, (R, H), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
as1_mx = torch.full((srows, H // 32), 127, dtype=torch.uint8, device=device)
a2_mx = torch.randint(0, 127, (R, I), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
as2_mx = torch.full((srows, I // 32), 127, dtype=torch.uint8, device=device)
t_dm1 = bench(lambda: gm_core.grouped_mm_mxfp8(a1_mx, w13_mx, as1_mx, w13_mxs, offsets, out=o1, out_dtype=torch.bfloat16), 6, 2)
t_dm2 = bench(lambda: gm_core.grouped_mm_mxfp8(a2_mx, w2_mx, as2_mx, w2_mxs, offsets, out=o2, out_dtype=torch.bfloat16), 6, 2)
print(f"  SKEWED cuDNN MXFP8: w13={t_dm1:.2f}ms + w2={t_dm2:.2f}ms = {t_dm1+t_dm2:.2f}ms (x4={(t_dm1+t_dm2)*4:.1f}ms vs R3 85.4ms!)", flush=True)

print("\n=== 3. Check humming_kernels direct Python API ===", flush=True)
try:
    import humming
    print("humming imported:", humming.__file__, dir(humming), flush=True)
except Exception as e:
    print("humming import err:", e, flush=True)
