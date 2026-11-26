#!/usr/bin/env python3
"""Exact kernel-by-kernel breakdown on Thor sm_110a:
1. Every op inside Inkling2Experts._nvfp4_routed & _mxfp8_routed at T=4, 8, 64, 8192
2. cuDNN FP4 & MXFP8 at T=8192 (skipping broken cute_128x256)
3. pico12 wk=4,8,16 & inkling_wide vs cuBLAS M-crossover
"""
import inspect, time, torch, flashinfer
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
import sglang.srt.models.inkling_common.inkling2_moe as moe_ops
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
import flashinfer.grouped_mm.core as gm_core

device = torch.device("cuda")
E, H, I = 128, 2304, 1152   # w13: (E, 2304, 2304), w2: (E, 2304, 1152)

print("=== 1. Inspect routed_expert_matmul & routed_swiglu_expert_matmul ===", flush=True)
print(inspect.getsource(moe_ops.routed_expert_matmul), flush=True)
print(inspect.getsource(moe_ops.routed_swiglu_expert_matmul), flush=True)

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

print("\n=== 2. Step-by-step NVFP4 MoE breakdown (w13: 2304x2304, w2: 2304x1152) ===", flush=True)
w13 = torch.randint(0, 256, (E, 2*I, H // 2), dtype=torch.uint8, device=device)
w13_s = torch.full((E, (2*I) * (H // 16)), 0x38, dtype=torch.uint8, device=device)
w13_amax = torch.ones((E,), dtype=torch.float32, device=device)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
w2_s = torch.full((E, H * (I // 16)), 0x38, dtype=torch.uint8, device=device)
w2_amax = torch.ones((E,), dtype=torch.float32, device=device)
w_denom = torch.full((E,), 6.0 * 448.0, dtype=torch.float32, device=device)

for T in (4, 8, 64, 8192):
    R = T * 8
    iters = 20 if T < 1000 else 6
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        sorted_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src_l.to(torch.int32)
        src2dst = torch.argsort(dst2src_l).to(torch.int32)
        gammas = weights.flatten()[dst2src_l]
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)
    t_w13_full = bench(lambda: moe_ops.routed_expert_matmul(x, dst2src, 8, w13, w13_s, counts, offsets, schedule), iters)
    acc1, x_amax1 = moe_ops.routed_expert_matmul(x, dst2src, 8, w13, w13_s, counts, offsets, schedule)
    t_w2_full = bench(lambda: moe_ops.routed_swiglu_expert_matmul(acc1, x_amax1, w13_amax, w_denom, gammas, 10.0, 10.0, w2, w2_s, counts, offsets, x.dtype, schedule), iters)
    acc2, x_amax2 = moe_ops.routed_swiglu_expert_matmul(acc1, x_amax1, w13_amax, w_denom, gammas, 10.0, 10.0, w2, w2_s, counts, offsets, x.dtype, schedule)
    t_partial = bench(lambda: moe_ops.routed_partial(acc2, offsets, src2dst, 8, nvfp4_scales=(x_amax2, w2_amax, w_denom)).to(torch.bfloat16), iters)
    # Time standalone quantize & standalone GEMM!
    from sglang.kernels.ops.moe.inkling2_experts_sm120 import nvfp4_routed_quantize
    t_q1 = bench(lambda: nvfp4_routed_quantize(x, dst2src, 8, offsets), iters)
    xv1, xs1, _ = nvfp4_routed_quantize(x, dst2src, 8, offsets)
    out1 = torch.empty((R, 2*I), dtype=torch.float32, device=device)
    t_g1 = bench(lambda: nvfp4_mod.routed_swap_matmul(xv1, xs1, w13, w13_s, counts, offsets, schedule, out1), iters)
    xv2 = torch.randint(0, 256, (R, I // 2), dtype=torch.uint8, device=device)
    xs2 = torch.full((xs1.shape[0], I // 16), 0x38, dtype=torch.uint8, device=device)
    out2 = torch.empty((R, H), dtype=torch.float32, device=device)
    t_g2 = bench(lambda: nvfp4_mod.routed_swap_matmul(xv2, xs2, w2, w2_s, counts, offsets, schedule, out2), iters)
    print(f"  T={T:4d}: w13_full={t_w13_full:6.3f} (q1={t_q1:5.3f}, gemm1={t_g1:5.3f}) | w2_full={t_w2_full:6.3f} (gemm2={t_g2:5.3f}, swiglu+q2={t_w2_full-t_g2:5.3f}) | partial={t_partial:5.3f} | TOTAL={t_w13_full+t_w2_full+t_partial:6.3f} ms", flush=True)

print("\n=== 3. cuDNN FP4 & MXFP8 at T=8192 (w13: 2304x2304 and w2: 2304x1152) ===", flush=True)
T = 8192; R = T * 8
ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
sorted_ids, _ = torch.sort(ids.to(torch.int16).flatten(), stable=True)
counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
srows = (R + 127 * E + 127) // 128 * 128
for label, No, Ko in (("w13_2304x2304", 2304, 2304), ("w2_2304x1152", 2304, 1152)):
    v = torch.randint(0, 256, (R, Ko // 2), dtype=torch.uint8, device=device)
    vs = torch.full((srows, Ko // 16), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    wt = torch.randint(0, 256, (E, No, Ko // 2), dtype=torch.uint8, device=device)
    ws = torch.full((E, No, Ko // 16), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    for odt, on in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        o = torch.empty((R, No), dtype=odt, device=device)
        dt = bench(lambda: flashinfer.grouped_mm_fp4(v, wt, vs, ws, offsets, out=o, out_dtype=odt, block_size=16), 8)
        print(f"  cudnn_fp4   {label:14s} {on}: {dt:6.3f} ms ({2*R*No*Ko/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
    # MXFP8
    amx = torch.randint(0, 127, (R, Ko), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    asmx = torch.full((srows, Ko // 32), 127, dtype=torch.uint8, device=device)
    wmx = torch.randint(0, 127, (E, No, Ko), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    wsmx = torch.full((E, No, Ko // 32), 127, dtype=torch.uint8, device=device)
    o = torch.empty((R, No), dtype=torch.bfloat16, device=device)
    dt = bench(lambda: gm_core.grouped_mm_mxfp8(amx, wmx, asmx, wsmx, offsets, out=o, out_dtype=torch.bfloat16), 8)
    print(f"  cudnn_mxfp8 {label:14s} bf16: {dt:6.3f} ms ({2*R*No*Ko/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)

print("\n=== 4. pico12 wk=4 vs 8 vs 16 & wide vs cuBLAS crossover on Thor ===", flush=True)
import inkling_pico12.ops as pico_ops
import inkling_pico12.build as pico_build
pico_ops.EXT = pico_build.load()
for name, Np, Kp, odt in (("lm_head", 201024, 2304, torch.float32), ("qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", 2304, 3072, torch.bfloat16)):
    w_bf_p = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf_p, name)
    for M in (4, 8):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        res = []
        for wk in (4, 8, 16):
            dt = bench(lambda: pico_ops.EXT.gemv(x, pack.code, pack.n, pack.k, o, pack.base, wk, True), 40, 5) * 1000
            res.append(f"wk={wk}:{dt:6.1f}us")
        print(f"  pico12 {name:8s} M={M}: " + "  ".join(res), flush=True)

import inkling_wide.build as wide_build
wide_ext = wide_build.load()
for name, Np, Kp, odt in (("qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", 2304, 3072, torch.bfloat16), ("lm_head", 201024, 2304, torch.float32)):
    w_bf_p = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf_p, name)
    print(f"  -- wide vs cuBLAS {name} ({Np}x{Kp}) --", flush=True)
    for M in (12, 16, 24, 32, 48, 64, 96, 128):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        dt_w = bench(lambda: wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base), 30, 5) * 1000
        dt_c = bench(lambda: F.linear(x, w_bf_p), 30, 5) * 1000
        win = "WIDE" if dt_w < dt_c else "cuBLAS"
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {win}", flush=True)
