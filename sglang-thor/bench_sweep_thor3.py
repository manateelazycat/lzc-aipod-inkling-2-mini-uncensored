#!/usr/bin/env python3
"""Part 3 Thor sm_110a shootout:
1. Verify cuDNN grouped_mm_fp4 EXACTNESS directly on SGLang nvfp4_routed_quantize (E=128, sparse T=16 & dense T=512)
2. Speed shootout across T=4, 8, 32, 64, 8192: CuTeDSL (128x128/128x256 fp32/bf16), cuDNN FP4 (fp32/bf16), cuDNN MXFP8
3. pico12 wk=4,8,16 & inkling_wide vs cuBLAS M-crossover on Thor 20 SMs
"""
import time, torch, cutlass, cutlass.cute as cute, flashinfer
import torch.nn.functional as F
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
from sglang.kernels.ops.moe.inkling2_experts_sm120 import nvfp4_routed_quantize
import flashinfer.grouped_mm.core as gm_core
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

print("=== 1. cuDNN grouped_mm_fp4 vs SGLang routed_swap_matmul on REAL SGLang nvfp4_routed_quantize ===", flush=True)
torch.manual_seed(0)
gs = torch.ones(1, dtype=torch.float32, device=device)
w_bf = torch.randn(E, N, K, dtype=torch.bfloat16, device=device) * 0.2
# Quantize weights cleanly (all scales small, no BF16 overflow!)
w_fp4_list, w_sf_list = [], []
for e in range(E):
    wf, ws = flashinfer.fp4_quantize(w_bf[e], gs, is_sf_swizzled_layout=True)
    w_fp4_list.append(wf)
    w_sf_list.append(ws.view(N, K // 16))
w_fp4 = torch.stack(w_fp4_list, 0)
w_sf_3d = torch.stack(w_sf_list, 0)         # (E, N, K//16) uint8 swizzled
w_sf_2d = w_sf_3d.flatten(1)                # (E, N*K//16) uint8 for SGLang

for T_test in (4, 16, 64, 512):
    R = T_test * 8
    x_bf = torch.randn(T_test, K, dtype=torch.bfloat16, device=device) * 0.2
    ids = torch.randint(0, E, (T_test, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T_test, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        _, dst2src, _, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        sorted_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src_l.to(torch.int32)
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)
    n_empty = (counts == 0).sum().item()
    x_fp4, x_sf_sg, x_amax = nvfp4_routed_quantize(x_bf, dst2src, 8, offsets)
    # SGLang reference (FP32)
    out_sg = torch.empty((R, N), dtype=torch.float32, device=device)
    nvfp4_mod.routed_swap_matmul(x_fp4, x_sf_sg, w_fp4, w_sf_2d, counts, offsets, schedule, out_sg)
    # Note: out_sg has huge values because nvfp4_routed_quantize multiplies scales by 6*448/amax (~500x) -> use FP32 out for cuDNN exactness!
    # Check what cuDNN expects for a_descale shape when some experts are empty vs non-empty!
    try:
        out_cd = flashinfer.grouped_mm_fp4(
            x_fp4, w_fp4, x_sf_sg.view(torch.float8_e4m3fn), w_sf_3d.view(torch.float8_e4m3fn),
            offsets, out_dtype=torch.float32, block_size=16
        )
        torch.cuda.synchronize()
        cos = F.cosine_similarity(out_sg.flatten(), out_cd.flatten(), dim=0).item()
        rel = (out_sg - out_cd).abs().max().item() / (out_sg.abs().max().item() + 1e-6)
        print(f"  T={T_test:3d} (R={R:4d}, empty={n_empty:3d}) sglang_sf_pad ({x_sf_sg.shape[0]} rows): cos={cos:.6f} rel_err={rel:.6f}", flush=True)
    except Exception as e:
        print(f"  T={T_test:3d} (R={R:4d}, empty={n_empty:3d}) sglang_sf_pad: ERR {str(e)[:140]}", flush=True)
    # Also check: what is sum(ceil(counts/128)*128) vs x_sf_sg.shape[0]?
    packed_rows = int(((counts + 127) // 128 * 128).sum().item())
    print(f"    (sum ceil128(counts)={packed_rows} vs x_sf_sg.shape[0]={x_sf_sg.shape[0]})", flush=True)

print("\n=== 2. Speed shootout across T=4, 8, 32, 64, 8192 ===", flush=True)
def compile_cute_nvfp4(tmn, out_cute_dt):
    g = nvfp4_mod._RoutedSwapGemm(E, N, K, "sm_100")
    g.gemm = nvfp4_mod.Sm100BlockScaledPersistentDenseGemmKernel(16, tmn, (1, 1), "sm_100")
    rows, srows, orows, blocks = cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    def fake(dt, sh, al=16):
        return make_fake_compact_tensor(dt, sh, stride_order=tuple(reversed(range(len(sh)))), assumed_align=al)
    return cute.compile(
        g,
        fake(cutlass.Uint8, (E, N, K // 2)),
        fake(cutlass.Uint8, (E * ((N + 127) // 128 * 128) * (K // 16),)),
        fake(cutlass.Uint8, (rows, K // 2)),
        fake(cutlass.Uint8, (srows, K // 16)),
        fake(out_cute_dt, (orows, N)),
        fake(cutlass.Int32, (E,), 4),
        fake(cutlass.Int32, (E + 1,), 4),
        fake(cutlass.Int32, (blocks,), 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )

compiled = {}
for tmn, cdt, tdt, label in (
    ((128, 128), cutlass.Float32, torch.float32, "cute_128x128_fp32"),
    ((128, 128), cutlass.BFloat16, torch.bfloat16, "cute_128x128_bf16"),
    ((128, 256), cutlass.Float32, torch.float32, "cute_128x256_fp32"),
    ((128, 256), cutlass.BFloat16, torch.bfloat16, "cute_128x256_bf16"),
):
    compiled[label] = (tmn, tdt, compile_cute_nvfp4(tmn, cdt))

w_mx = torch.randint(0, 127, (E, N, K), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
ws_mx = torch.full((E, N, K // 32), 127, dtype=torch.uint8, device=device)

for T in (4, 8, 32, 64, 8192):
    R = T * 8
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        _, _, _, counts, offsets, _, _, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        sorted_ids, _ = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
    srows = (R + 127 * E + 127) // 128 * 128
    vals = torch.randint(0, 256, (R, K // 2), dtype=torch.uint8, device=device)
    xs = torch.full((srows, K // 16), 0x38, dtype=torch.uint8, device=device)
    iters = 20 if T < 1000 else 8
    print(f"  -- T={T:4d} (R={R:5d}) --", flush=True)
    for label, (tmn, tdt, fn) in compiled.items():
        _, sched_t = compute_expert_block_metadata(counts, R, block_size_m=tmn[1])
        out = torch.empty((R, N), dtype=tdt, device=device)
        for _ in range(3): fn(w_fp4, w_sf_2d.flatten(), vals, xs, out, counts, offsets, sched_t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): fn(w_fp4, w_sf_2d.flatten(), vals, xs, out, counts, offsets, sched_t)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1000
        print(f"    {label:20s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
    # cuDNN FP4 BF16-out & FP32-out with FULL padded xs!
    a_sf_c = xs.view(torch.float8_e4m3fn)
    b_sf_c = w_sf_3d.view(torch.float8_e4m3fn)
    for odt, oname in ((torch.bfloat16, "cudnn_fp4_bf16"), (torch.float32, "cudnn_fp4_fp32")):
        out_c = torch.empty((R, N), dtype=odt, device=device)
        try:
            for _ in range(3):
                flashinfer.grouped_mm_fp4(vals, w_fp4, a_sf_c, b_sf_c, offsets, out=out_c, out_dtype=odt, block_size=16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                flashinfer.grouped_mm_fp4(vals, w_fp4, a_sf_c, b_sf_c, offsets, out=out_c, out_dtype=odt, block_size=16)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters * 1000
            print(f"    {oname:20s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
        except Exception as e:
            print(f"    {oname:20s}: ERR {str(e)[:120]}", flush=True)
    # cuDNN MXFP8 BF16-out with FULL padded as_mx!
    a_mx = torch.randint(0, 127, (R, K), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    as_mx = torch.full((srows, K // 32), 127, dtype=torch.uint8, device=device)
    out_bf = torch.empty((R, N), dtype=torch.bfloat16, device=device)
    try:
        for _ in range(3):
            gm_core.grouped_mm_mxfp8(a_mx, w_mx, as_mx, ws_mx, offsets, out=out_bf, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            gm_core.grouped_mm_mxfp8(a_mx, w_mx, as_mx, ws_mx, offsets, out=out_bf, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1000
        print(f"    {'cudnn_mxfp8_bf16':20s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
    except Exception as e:
        print(f"    {'cudnn_mxfp8_bf16':20s}: ERR {str(e)[:120]}", flush=True)

print("\n=== 3. pico12 wk=4 vs 8 vs 16 & wide vs cuBLAS crossover on Thor ===", flush=True)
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
            for _ in range(5): pico_ops.EXT.gemv(x, pack.code, pack.n, pack.k, o, pack.base, wk, True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(40): pico_ops.EXT.gemv(x, pack.code, pack.n, pack.k, o, pack.base, wk, True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 40 * 1e6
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
        for _ in range(5): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
        torch.cuda.synchronize()
        dt_w = (time.perf_counter() - t0) / 30 * 1e6
        for _ in range(5): F.linear(x, w_bf_p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): F.linear(x, w_bf_p)
        torch.cuda.synchronize()
        dt_c = (time.perf_counter() - t0) / 30 * 1e6
        win = "WIDE" if dt_w < dt_c else "cuBLAS"
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {win}", flush=True)
