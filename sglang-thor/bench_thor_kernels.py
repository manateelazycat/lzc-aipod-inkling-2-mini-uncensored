#!/usr/bin/env python3
"""Microbenchmark Thor T5000 (sm_110a) Inkling-2-Mini kernels inside SGLang container."""
import json, os, time, torch, flashinfer

import inkling_thor
inkling_thor.install()

from sglang.kernels.ops.gemm.inkling2_nvfp4 import routed_expert_matmul, routed_swiglu_expert_matmul
from sglang.kernels.ops.gemm.inkling2_mxfp8 import routed_expert_matmul as mxfp8_mm
from sglang.kernels.ops.moe.inkling2_moe import routed_rows, unweighted_post_reorder
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import (
    compute_grouped_gemm_metadata, compute_expert_block_metadata, get_src2dst
)

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

print("=== 1. FULL Stock _nvfp4_routed (w13 + swiglu + w2 + combine) ===", flush=True)
w13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
w13_s = torch.full((E, ((N + 127) // 128 * 128) * (K // 16)), 0x38, dtype=torch.uint8, device=device)
w2 = torch.randint(0, 256, (E, K, (N // 2) // 2), dtype=torch.uint8, device=device)
w2_s = torch.full((E, ((K + 127) // 128 * 128) * ((N // 2) // 16)), 0x38, dtype=torch.uint8, device=device)
w13_amax = torch.ones(E, dtype=torch.float32, device=device)
w2_amax = torch.ones(E, dtype=torch.float32, device=device)
denom = torch.tensor(1.0, dtype=torch.float32, device=device)

for T in (4, 8, 32, 64, 8192):
    x = torch.randn(T, K, dtype=torch.bfloat16, device=device)
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if T * 8 <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(
            ids.flatten(), weights.flatten(), 0, E, E
        )
    else:
        sorted_ids, dst2src = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src.int()
        src2dst = get_src2dst(dst2src)
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        gammas = weights.flatten()[dst2src]
        _, schedule = compute_expert_block_metadata(counts, ids.numel(), block_size_m=128)

    def run_stock():
        acc, amax = routed_expert_matmul(x, dst2src, 8, w13, w13_s, counts, offsets, schedule)
        acc, amax = routed_swiglu_expert_matmul(
            acc, amax, w13_amax, denom, gammas, 7.0, 7.0, w2, w2_s, counts, offsets, torch.bfloat16, schedule
        )
        down = routed_rows(acc, offsets, out_dtype=torch.bfloat16, nvfp4_scales=(amax, w2_amax, denom))
        return unweighted_post_reorder(down, src2dst, 8)

    for _ in range(3):
        run_stock()
    torch.cuda.synchronize()
    iters = 15 if T < 1000 else 5
    t0 = time.perf_counter()
    for _ in range(iters):
        run_stock()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1000
    print(f"  T={T:4d} ({T*8:5d} routed): {dt:7.3f} ms  | x44 layers = {dt*44:7.1f} ms", flush=True)

print("\n=== 2. inkling_attn (4w vs 8w) at 8K ===", flush=True)
import inkling_attn.ops as attn_ops
T = 8192
q = torch.randn(T, 24, 128, dtype=torch.bfloat16, device=device)
kc = torch.randn(128, 128, 8, 128, dtype=torch.bfloat16, device=device)
vc = torch.randn(128, 128, 8, 128, dtype=torch.bfloat16, device=device)
pt = torch.arange(128, dtype=torch.int32, device=device).unsqueeze(0)
cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
seq_k = torch.tensor([T], dtype=torch.int32, device=device)
r = torch.randn(T, 24, 16, dtype=torch.bfloat16, device=device)
proj = torch.randn(16, 1024, dtype=torch.bfloat16, device=device)
out = torch.empty(T, 24, 128, dtype=torch.float32, device=device)
gate = torch.randn(T, 24 * 128, dtype=torch.bfloat16, device=device)
sinks = torch.randn(T, 24, dtype=torch.bfloat16, device=device)
y = torch.empty_like(gate)

for wleft, label in ((1023, "SWA-1024-gated"), (None, "Global-8K")):
    for warps in (4, 8):
        attn_ops.WARPS = warps
        for _ in range(3):
            attn_ops.prefill_attention(
                q, kc, vc, pt, cu_q, seq_k, r, proj, 128**-0.5,
                window_left=wleft, out=out,
                gate=gate if wleft else None, sinks=sinks if wleft else None, y=y if wleft else None,
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            attn_ops.prefill_attention(
                q, kc, vc, pt, cu_q, seq_k, r, proj, 128**-0.5,
                window_left=wleft, out=out,
                gate=gate if wleft else None, sinks=sinks if wleft else None, y=y if wleft else None,
            )
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 10 * 1000
        mult = 40 if wleft else 8
        print(f"  {label:15s} warps={warps}: {dt:6.3f} ms  | x{mult:2d} visits = {dt*mult:6.1f} ms", flush=True)

print("\n=== 3. pico12 wk=8 vs wk=16 on Thor 20 SMs ===", flush=True)
import inkling_pico12.build as pico_build
ext = pico_build.load()
for name, Np, Kp in (("lm_head", 201024, 2304), ("qkvr", 8600, 2304), ("wo_ud", 2304, 3072)):
    w = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    code, lut, esc = ext.encode(w)
    for M in (4, 8):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=torch.float32 if name == "lm_head" else torch.bfloat16, device=device)
        for wk in (4, 8, 16):
            try:
                for _ in range(3): ext.gemv(x, code, lut, esc, o, wk, 1)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(30): ext.gemv(x, code, lut, esc, o, wk, 1)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / 30 * 1000
                print(f"  pico12 {name:8s} M={M} wk={wk:2d}: {dt*1000:7.1f} us", flush=True)
            except Exception as e:
                print(f"  pico12 {name:8s} M={M} wk={wk:2d}: ERR {e}", flush=True)
