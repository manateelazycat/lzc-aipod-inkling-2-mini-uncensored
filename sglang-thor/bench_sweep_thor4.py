#!/usr/bin/env python3
"""Quick 20-second check on Thor sm_110a:
1. pico12 wk=4 vs 8 vs 16 & wide vs cuBLAS M-crossover (using real Pack fields)
2. MXFP8 MoE (_mxfp8_routed) timing at T=4, 8, 32, 64, 8192
3. humming_kernels NVFP4 full layer (w13 + swiglu + w2) vs SGLang _nvfp4_routed at T=4, 8, 16, 32, 48, 64
4. Inspect inkling2_cute_grouped_nvfp4 epilogue (for fusing BF16 scale + store!)
"""
import inspect, time, torch
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()

device = torch.device("cuda")
def bench(fn, iters=20, warm=4):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

print("=== 1. pico12 wk=4 vs 8 vs 16 & wide vs cuBLAS crossover ===", flush=True)
import inkling_pico12.ops as pico_ops
import inkling_pico12.build as pico_build
pico_ops.EXT = pico_build.load()
print("Pack fields:", pico_ops.Pack.__annotations__ if hasattr(pico_ops.Pack, "__annotations__") else dir(pico_ops.Pack), flush=True)
for name, Np, Kp, odt in (("lm_head", 201024, 2304, torch.float32), ("qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", 2304, 3072, torch.bfloat16)):
    w_bf_p = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf_p, name)
    for M in (4, 8):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        res = []
        for wk in (4, 8, 16):
            pico_ops.SET.wk = wk
            dt = bench(lambda: pico_ops.gemv(x, pack, o), 40, 5) * 1000
            res.append(f"wk={wk}:{dt:6.1f}us")
        print(f"  pico12 {name:8s} M={M}: " + "  ".join(res), flush=True)

import inkling_wide.ops as wide_ops
import inkling_wide.build as wide_build
wide_ops.EXT = wide_build.load()
wide_ops.SET.sms = 20
for name, kind, Np, Kp, odt in (("qkvr", "qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", "wo", 2304, 3072, torch.bfloat16), ("lm_head", "head", 201024, 2304, torch.float32)):
    w_bf_p = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf_p, name)
    entry = wide_ops.make(w_bf_p, name, kind, pack)
    wide_ops.ensure_workspace([entry], 1, 256, device, grow=True)
    print(f"  -- wide vs cuBLAS {name} ({Np}x{Kp}) --", flush=True)
    for M in (12, 16, 24, 32, 48, 64, 96, 128):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        dt_w = bench(lambda: wide_ops.linear(x, entry, odt, o), 30, 5) * 1000
        dt_c = bench(lambda: F.linear(x, w_bf_p), 30, 5) * 1000
        win = "WIDE" if dt_w < dt_c else "cuBLAS"
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {win}", flush=True)

print("\n=== 2. Inspect inkling2_cute_grouped_nvfp4 epilogue & inkling2_nvfp4.py ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_nvfp4 as nv4_wrap
print(inspect.getsource(nv4_wrap), flush=True)

print("\n=== 3. MXFP8 MoE breakdown at T=4, 8, 32, 64, 8192 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_mxfp8 as mx_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
print("mx_mod funcs:", [x for x in dir(mx_mod) if "mxfp8" in x or "routed" in x], flush=True)
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod
E, H, I = 128, 2304, 1152
w13_mx = torch.randint(0, 127, (E, 2*I, H), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w13_mxs = torch.full((E, 2*I, H // 32), 127, dtype=torch.uint8, device=device)
w2_mx = torch.randint(0, 127, (E, H, I), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w2_mxs = torch.full((E, H, I // 32), 127, dtype=torch.uint8, device=device)
for T in (4, 8, 32, 64, 8192):
    R = T * 8
    iters = 15 if T < 1000 else 5
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, metadata = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        sorted_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src_l.to(torch.int32)
        gammas = weights.flatten()[dst2src_l]
        counts, offsets, metadata_a, metadata_b = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        metadata = (counts, offsets, metadata_a, metadata_b)
    try:
        t1 = bench(lambda: moe_cls_mod.mxfp8_routed_matmul(x, dst2src, 8, w13_mx, w13_mxs, metadata), iters)
        gu = moe_cls_mod.mxfp8_routed_matmul(x, dst2src, 8, w13_mx, w13_mxs, metadata)
        t2 = bench(lambda: moe_cls_mod.mxfp8_routed_swiglu_matmul(gu, gammas, 10.0, 10.0, w2_mx, w2_mxs, metadata, T), iters)
        print(f"  MXFP8 T={T:4d}: w13={t1:6.3f} ms  w2={t2:6.3f} ms  TOTAL={t1+t2:6.3f} ms (x4={(t1+t2)*4:5.2f} ms)", flush=True)
    except Exception as e:
        print(f"  MXFP8 T={T:4d}: ERR {str(e)[:140]}", flush=True)
