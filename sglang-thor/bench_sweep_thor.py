#!/usr/bin/env python3
"""Comprehensive Thor sm_110a microbenchmark & kernel inspection sweep:
1. Inspect flashinfer grouped_mm_fp4 cuDNN scale layout & verify numerical match
2. inkling2_cute_grouped_nvfp4 tile sweep (128,64)/(128,128)/(128,256) + BF16 output test
3. pico12 wk=4 vs 8 vs 16 + inkling_wide vs cuBLAS M-crossover on Thor 20 SMs
4. Inspect flash_attn/cute/interface.py bias tile_m & flash_attention_v4.py
5. Inspect inkling2_mxfp8 & test faster MXFP8 MoE options
"""
import inspect, time, torch, cutlass, cutlass.cute as cute, flashinfer
import torch.nn.functional as F
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
import flashinfer.grouped_mm.core as gm_core

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

print("=== 1. Inspect flashinfer.grouped_mm.core (cuDNN fp4) ===", flush=True)
print("dir(gm_core):", [x for x in dir(gm_core) if "fp4" in x or "cudnn" in x or "grouped" in x], flush=True)
src_g = inspect.getsource(gm_core.grouped_mm_fp4)
print(src_g, flush=True)
for fn_name in ("_grouped_mm_fp4_cudnn", "_cudnn_grouped_mm_fp4", "cudnn_grouped_mm_fp4", "_build_cudnn_graph", "_run_cudnn"):
    fn = getattr(gm_core, fn_name, None)
    if fn is not None:
        print(f"--- {fn_name} ---", flush=True)
        print(inspect.getsource(fn)[:2000], flush=True)

# Check flashinfer.gemm.gemm_base or cudnn backend module
import flashinfer.grouped_mm as gm_pkg
print("gm_pkg file:", gm_pkg.__file__, flush=True)
import os, glob
for p in sorted(glob.glob(os.path.dirname(gm_pkg.__file__) + "/*.py")):
    print(" ", p, flush=True)

print("\n=== 2. Inspect FA4 SM100 bias tile_m & flash_attention_v4 ===", flush=True)
import sglang.kernels.ops.attention.flash_attention_v4 as fa4_mod
import sglang.kernels.ops.attention.flash_attn.cute.interface as fa4_iface
print("fa4_mod:", fa4_mod.__file__, flush=True)
print(inspect.getsource(fa4_mod.flash_attn_varlen_func)[:1800], flush=True)
iface_src = inspect.getsource(fa4_iface)
for i, line in enumerate(iface_src.splitlines(), 1):
    if any(k in line for k in ("rel_bias_presheared", "shear", "bias_tile", "tile_m", "SM100", "sm_100")):
        print(f"  iface:{i}: {line}", flush=True)

print("\n=== 3. inkling2_cute_grouped_nvfp4 tile & dtype sweep on Thor sm_110a ===", flush=True)
print("nvfp4_mod source snippet:", flush=True)
nv_src = inspect.getsource(nvfp4_mod._RoutedSwapGemm)
print(nv_src[:2000], flush=True)

w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
ws = torch.full((E * ((N + 127) // 128 * 128) * (K // 16),), 0x38, dtype=torch.uint8, device=device)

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

configs = [
    ((128, 64), cutlass.Float32, torch.float32, "128x64_fp32"),
    ((128, 128), cutlass.Float32, torch.float32, "128x128_fp32"),
    ((128, 256), cutlass.Float32, torch.float32, "128x256_fp32"),
    ((128, 64), cutlass.BFloat16, torch.bfloat16, "128x64_bf16"),
    ((128, 128), cutlass.BFloat16, torch.bfloat16, "128x128_bf16"),
    ((128, 256), cutlass.BFloat16, torch.bfloat16, "128x256_bf16"),
]
compiled = {}
for tmn, cdt, tdt, label in configs:
    try:
        compiled[label] = (tmn, tdt, compile_cute_nvfp4(tmn, cdt))
        print(f"  compiled {label} OK", flush=True)
    except Exception as e:
        print(f"  compile {label} ERR: {str(e)[:140]}", flush=True)

for T in (4, 8, 64, 8192):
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
    print(f"  -- T={T:4d} (R={R:5d}) --", flush=True)
    for label, (tmn, tdt, fn) in compiled.items():
        _, sched_t = compute_expert_block_metadata(counts, R, block_size_m=tmn[1])
        out = torch.empty((R, N), dtype=tdt, device=device)
        try:
            for _ in range(3): fn(w, ws, vals, xs, out, counts, offsets, sched_t)
            torch.cuda.synchronize()
            iters = 20 if T < 1000 else 8
            t0 = time.perf_counter()
            for _ in range(iters): fn(w, ws, vals, xs, out, counts, offsets, sched_t)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters * 1000
            print(f"    {label:14s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
        except Exception as e:
            print(f"    {label:14s}: ERR {str(e)[:120]}", flush=True)

print("\n=== 4. pico12 wk=4 vs 8 vs 16 & wide vs cuBLAS crossover on Thor ===", flush=True)
import inkling_pico12.ops as pico_ops
import inkling_pico12.build as pico_build
pico_ops.EXT = pico_build.load()
for name, Np, Kp, odt in (("lm_head", 201024, 2304, torch.float32), ("qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", 2304, 3072, torch.bfloat16)):
    w_bf = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf, name)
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
    w_bf = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w_bf, name)
    print(f"  -- wide vs cuBLAS {name} ({Np}x{Kp}) --", flush=True)
    for M in (12, 16, 24, 32, 48, 64, 96, 128):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        # wide
        try:
            for _ in range(5): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
            torch.cuda.synchronize()
            dt_w = (time.perf_counter() - t0) / 30 * 1e6
        except Exception as e:
            dt_w = -1
        # cuBLAS
        for _ in range(5): F.linear(x, w_bf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): F.linear(x, w_bf)
        torch.cuda.synchronize()
        dt_c = (time.perf_counter() - t0) / 30 * 1e6
        win = "WIDE" if (dt_w > 0 and dt_w < dt_c) else "cuBLAS"
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {win}", flush=True)

print("\n=== 5. Inspect inkling2_mxfp8 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_mxfp8 as mx_mod
print("mx_mod:", mx_mod.__file__, flush=True)
print(inspect.getsource(mx_mod)[:2500], flush=True)
