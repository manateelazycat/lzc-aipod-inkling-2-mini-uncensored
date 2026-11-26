#!/usr/bin/env python3
"""Part 2 Thor sm_110a shootout (robust try/except per section):
1. cuDNN grouped_mm_fp4 exactness check (E=1 and E=128, out_dtype=fp32 & bf16, flashinfer.fp4_quantize!)
2. Speed shootout: cute_128x128_fp32/bf16, cute_128x256_fp32/bf16, cudnn_fp4_bf16/fp32, cudnn_mxfp8_bf16
3. pico12 wk=4,8,16 & inkling_wide vs cuBLAS M-crossover on Thor 20 SMs
"""
import time, torch, cutlass, cutlass.cute as cute, flashinfer
import torch.nn.functional as F
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
import flashinfer.grouped_mm.core as gm_core
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

print("=== 1. cuDNN grouped_mm_fp4 EXACTNESS (E=1 and E=4, FP32 output, small scales) ===", flush=True)
try:
    torch.manual_seed(0)
    # Build clean NVFP4 data via flashinfer.fp4_quantize!
    # E=1, R=128 (exact 128-row multiple)
    R1 = 128
    x1_bf = torch.randn(R1, K, dtype=torch.bfloat16, device=device) * 0.2
    w1_bf = torch.randn(1, N, K, dtype=torch.bfloat16, device=device) * 0.2
    gs = torch.ones(1, dtype=torch.float32, device=device)
    x1_fp4, x1_sf_swz = flashinfer.fp4_quantize(x1_bf, gs, is_sf_swizzled_layout=True)
    x1_fp4_l, x1_sf_lin = flashinfer.fp4_quantize(x1_bf, gs, is_sf_swizzled_layout=False)
    w1_fp4, w1_sf_swz = flashinfer.fp4_quantize(w1_bf[0], gs, is_sf_swizzled_layout=True)
    w1_fp4 = w1_fp4.unsqueeze(0)
    w1_sf_swz = w1_sf_swz.view(1, N, K // 16)
    _, w1_sf_lin = flashinfer.fp4_quantize(w1_bf[0], gs, is_sf_swizzled_layout=False)
    w1_sf_lin = w1_sf_lin.view(1, N, K // 16)
    # Reference FP32 matmul of original BF16
    ref_bf = (x1_bf.float() @ w1_bf[0].float().T)
    # Reference SGLang routed_swap_matmul (needs scale_rows = cdiv(R1 + 127*1, 128)*128 = 256!)
    off1 = torch.tensor([0, R1], dtype=torch.int32, device=device)
    cnt1 = torch.tensor([R1], dtype=torch.int32, device=device)
    _, sch1 = compute_expert_block_metadata(cnt1, R1, block_size_m=128)
    x1_sf_pad = torch.zeros((256, K // 16), dtype=torch.uint8, device=device)
    x1_sf_pad[:R1] = x1_sf_swz
    out_sg = torch.empty((R1, N), dtype=torch.float32, device=device)
    nvfp4_mod.routed_swap_matmul(x1_fp4, x1_sf_pad, w1_fp4, w1_sf_swz.flatten(1), cnt1, off1, sch1, out_sg)
    print(f"  SGLang vs BF16-ref: cos={F.cosine_similarity(ref_bf.flatten(), out_sg.flatten(), dim=0).item():.6f} max_err={(ref_bf-out_sg).abs().max().item():.4f}", flush=True)
    for label, asf, bsf in (
        ("fi_swz_e4m3", x1_sf_swz.view(torch.float8_e4m3fn), w1_sf_swz.view(torch.float8_e4m3fn)),
        ("fi_lin_e4m3", x1_sf_lin.view(torch.float8_e4m3fn), w1_sf_lin.view(torch.float8_e4m3fn)),
        ("swzA_linB", x1_sf_swz.view(torch.float8_e4m3fn), w1_sf_lin.view(torch.float8_e4m3fn)),
        ("linA_swzB", x1_sf_lin.view(torch.float8_e4m3fn), w1_sf_swz.view(torch.float8_e4m3fn)),
    ):
        try:
            out_c = flashinfer.grouped_mm_fp4(x1_fp4, w1_fp4, asf, bsf, off1, out_dtype=torch.bfloat16, block_size=16)
            torch.cuda.synchronize()
            cos_sg = F.cosine_similarity(out_sg.flatten(), out_c.float().flatten(), dim=0).item()
            err_sg = (out_sg - out_c.float()).abs().max().item()
            print(f"  cuDNN E=1 [{label:12s}]: cos_vs_sglang={cos_sg:.6f} max_err={err_sg:.4f}", flush=True)
        except Exception as e:
            print(f"  cuDNN E=1 [{label:12s}]: ERR {str(e)[:120]}", flush=True)

    # Now test E=4 with UNEVEN expert counts [17, 53, 0, 58] -> total R=128!
    counts4 = torch.tensor([17, 53, 0, 58], dtype=torch.int32, device=device)
    off4 = torch.tensor([0, 17, 70, 70, 128], dtype=torch.int32, device=device)
    w4_bf = torch.randn(4, N, K, dtype=torch.bfloat16, device=device) * 0.2
    w4_fp4_l, w4_sf_l = [], []
    for e in range(4):
        wf, ws = flashinfer.fp4_quantize(w4_bf[e], gs, is_sf_swizzled_layout=True)
        w4_fp4_l.append(wf); w4_sf_l.append(ws.view(N, K // 16))
    w4_fp4 = torch.stack(w4_fp4_l, 0)
    w4_sf = torch.stack(w4_sf_l, 0)
    # Reference per expert
    ref4 = torch.empty((128, N), dtype=torch.float32, device=device)
    for e in range(4):
        s, t_ = off4[e].item(), off4[e+1].item()
        if t_ > s:
            ref4[s:t_] = x1_bf[s:t_].float() @ w4_bf[e].float().T
    # Test cuDNN on E=4 uneven with globally swizzled x1_sf_swz vs per-expert swizzled!
    out_c4_glob = flashinfer.grouped_mm_fp4(
        x1_fp4, w4_fp4, x1_sf_swz.view(torch.float8_e4m3fn), w4_sf.view(torch.float8_e4m3fn),
        off4, out_dtype=torch.bfloat16, block_size=16
    )
    torch.cuda.synchronize()
    print(f"  cuDNN E=4 uneven [global_swz_A]: cos_vs_bf16={F.cosine_similarity(ref4.flatten(), out_c4_glob.float().flatten(), dim=0).item():.6f} max_err={(ref4-out_c4_glob.float()).abs().max().item():.4f}", flush=True)
    # Also test per-expert swizzled (padded to 128 per expert -> 384 rows!)
    x4_per_sf = []
    for e in range(4):
        s, t_ = off4[e].item(), off4[e+1].item()
        if t_ > s:
            _, sf_e = flashinfer.fp4_quantize(x1_bf[s:t_], gs, is_sf_swizzled_layout=True)
            x4_per_sf.append(sf_e)
    x4_per_sf = torch.cat(x4_per_sf, dim=0)
    print(f"  per-expert padded sf shape: {x4_per_sf.shape}", flush=True)
    try:
        out_c4_per = flashinfer.grouped_mm_fp4(
            x1_fp4, w4_fp4, x4_per_sf.view(torch.float8_e4m3fn), w4_sf.view(torch.float8_e4m3fn),
            off4, out_dtype=torch.bfloat16, block_size=16
        )
        torch.cuda.synchronize()
        print(f"  cuDNN E=4 uneven [per_exp_sf_A]: cos_vs_bf16={F.cosine_similarity(ref4.flatten(), out_c4_per.float().flatten(), dim=0).item():.6f} max_err={(ref4-out_c4_per.float()).abs().max().item():.4f}", flush=True)
    except Exception as e:
        print(f"  cuDNN E=4 uneven [per_exp_sf_A]: ERR {str(e)[:120]}", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()

print("\n=== 2. Speed shootout: CuTeDSL (128x128 & 128x256, fp32 & bf16) vs cuDNN FP4 & MXFP8 ===", flush=True)
w_fp4 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
w_sf_swz = torch.full((E, N * (K // 16)), 0x38, dtype=torch.uint8, device=device)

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
        for _ in range(3): fn(w_fp4, w_sf_swz.flatten(), vals, xs, out, counts, offsets, sched_t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): fn(w_fp4, w_sf_swz.flatten(), vals, xs, out, counts, offsets, sched_t)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1000
        print(f"    {label:20s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
    # cuDNN FP4 BF16-out
    a_sf_c = xs[:R].view(torch.float8_e4m3fn)
    b_sf_c = w_sf_swz.view(E, N, K // 16).view(torch.float8_e4m3fn)
    out_bf = torch.empty((R, N), dtype=torch.bfloat16, device=device)
    try:
        for _ in range(3):
            flashinfer.grouped_mm_fp4(vals, w_fp4, a_sf_c, b_sf_c, offsets, out=out_bf, out_dtype=torch.bfloat16, block_size=16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            flashinfer.grouped_mm_fp4(vals, w_fp4, a_sf_c, b_sf_c, offsets, out=out_bf, out_dtype=torch.bfloat16, block_size=16)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1000
        print(f"    {'cudnn_fp4_bf16':20s}: {dt:6.3f} ms ({2*R*N*K/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
    except Exception as e:
        print(f"    {'cudnn_fp4_bf16':20s}: ERR {str(e)[:120]}", flush=True)
    # cuDNN MXFP8 BF16-out
    a_mx = torch.randint(0, 127, (R, K), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    as_mx = torch.full((R, K // 32), 127, dtype=torch.uint8, device=device)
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
        for _ in range(5): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): wide_ext.gemm(x, pack.code, pack.n, pack.k, o, pack.base)
        torch.cuda.synchronize()
        dt_w = (time.perf_counter() - t0) / 30 * 1e6
        for _ in range(5): F.linear(x, w_bf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30): F.linear(x, w_bf)
        torch.cuda.synchronize()
        dt_c = (time.perf_counter() - t0) / 30 * 1e6
        win = "WIDE" if dt_w < dt_c else "cuBLAS"
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {win}", flush=True)
