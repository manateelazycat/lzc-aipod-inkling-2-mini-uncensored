#!/usr/bin/env python3
"""Prototype & verify R3 Thor sm_110a breakthroughs:
1. Captured Global FA4 tcgen05 with torch.where(fits, cu_q, none) + presheared bias
2. Inspect CuTeDSL tTR_rAcc layout & prototype BF16-scaled epilogue + BF16 swiglu_quantize
3. MXFP8 MoE Triton BM=32 vs 64 vs 128 vs cuDNN at T=4, 8, 64, 8192
"""
import inspect, time, torch, cutlass, cutlass.cute as cute, triton, triton.language as tl
import torch.nn.functional as F
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import inkling_prefill; inkling_prefill.install(levers=("bias_layout",))

device = torch.device("cuda")
def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

print("=== 1. Verify Captured Global FA4 tcgen05 (fits=True and fits=False) ===", flush=True)
import sglang.kernels.ops.attention.flash_attention_v4 as fa4_mod
from sglang.kernels.ops.attention.flash_attn.cute import interface as fa4_iface
from inkling_prefill import bias_layout

T = 8192; H = 24; KVH = 8; D = 128
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=device)
k_cache = torch.randn(64, 128, KVH, D, dtype=torch.bfloat16, device=device)
v_cache = torch.randn(64, 128, KVH, D, dtype=torch.bfloat16, device=device)
pt = torch.arange(64, dtype=torch.int32, device=device).view(1, 64)
cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
none_q = torch.zeros_like(cu_q)
seq_k = torch.tensor([T], dtype=torch.int32, device=device)
r = torch.randn(T, H, 16, dtype=torch.bfloat16, device=device) * 0.2
proj = torch.randn(16, 1024, dtype=torch.bfloat16, device=device) * 0.2
fits = torch.tensor([True], dtype=torch.bool, device=device)
out_cap = torch.empty((T, H, D), dtype=torch.float32, device=device)
# Warmup eager before capture
def run_global_fa4():
    cu_eff = torch.where(fits, cu_q, none_q)
    sh = bias_layout.sheared_rel_bias(r, proj, cu_eff, seq_k, False, 0, empty=fa4_iface._shear_bias_empty, tile_m=128)
    return fa4_mod.flash_attn_varlen_func(
        q=q, k=k_cache, v=v_cache, cu_seqlens_q=cu_eff, seqused_k=seq_k,
        max_seqlen_q=T, max_seqlen_k=T, page_table=pt, softmax_scale=D**-0.5,
        causal=True, window_size=(-1, -1), pack_gqa=False, rel_bias=sh[:T],
        rel_bias_presheared=True, return_softmax_lse=True, out=out_cap,
    )
_, lse_ref = run_global_fa4()
ref_out = out_cap.clone()
torch.cuda.synchronize()
# Capture in CUDA graph!
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    _, lse_g = run_global_fa4()
out_cap.zero_()
fits.fill_(True)
g.replay()
torch.cuda.synchronize()
err_t = (out_cap - ref_out).abs().max().item()
# Also test fits=False!
out_cap.fill_(123.0)
fits.fill_(False)
g.replay()
torch.cuda.synchronize()
unchanged_f = (out_cap == 123.0).all().item()
fits.fill_(True)
dt_g = bench(lambda: g.replay(), 10, 3)
print(f"  Global FA4 CUDA graph 8K: fits=True max_err={err_t:.3e}, fits=False untouched={unchanged_f}, time={dt_g:.3f} ms (x8={dt_g*8:.1f} ms)", flush=True)

print("\n=== 2. MXFP8 MoE Triton BM=32 vs 64 vs 128 at T=8192 & T=64 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_mxfp8 as mx_mod
from triton.tools.tensor_descriptor import TensorDescriptor
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
E, H_dim, I_dim = 128, 2304, 1152
w13_mx = torch.randint(0, 127, (E, 2*I_dim, H_dim), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w13_mxs = torch.full((E, 2*I_dim, H_dim // 32), 127, dtype=torch.uint8, device=device)
w2_mx = torch.randint(0, 127, (E, H_dim, I_dim), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w2_mxs = torch.full((E, H_dim, I_dim // 32), 127, dtype=torch.uint8, device=device)

for T_m in (64, 8192):
    R = T_m * 8
    x = torch.randn(T_m, H_dim, dtype=torch.bfloat16, device=device) * 0.2
    ids = torch.randint(0, E, (T_m, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T_m, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        sorted_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src_l.to(torch.int32)
        gammas = weights.flatten()[dst2src_l]
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)
    meta = (counts, offsets, schedule)
    iters = 15 if T_m < 1000 else 5
    t1 = bench(lambda: mx_mod.routed_expert_matmul(x, dst2src, 8, w13_mx, w13_mxs, meta), iters)
    gu = mx_mod.routed_expert_matmul(x, dst2src, 8, w13_mx, w13_mxs, meta)
    t2 = bench(lambda: mx_mod.routed_swiglu_expert_matmul(gu, gammas, 10.0, 10.0, w2_mx, w2_mxs, meta, T_m), iters)
    print(f"  Stock MXFP8 T={T_m:4d}: w13={t1:6.3f} ms  w2={t2:6.3f} ms  TOTAL={t1+t2:6.3f} ms (x4={(t1+t2)*4:5.1f} ms)", flush=True)
    if T_m == 8192:
        # Quantize once and sweep BM, BK, num_warps on w13!
        vals, xs = mx_mod.mxfp8_quantize(x)
        out_mx = torch.empty((R, 2*I_dim), dtype=torch.bfloat16, device=device)
        for bm, bk, nw, ns in ((32, 256, 4, 3), (64, 256, 8, 3), (128, 128, 8, 3), (128, 256, 8, 2), (64, 128, 4, 3)):
            try:
                td = TensorDescriptor.from_tensor(w13_mx.view(E * 2 * I_dim, H_dim), [128, bk])
                dt = bench(lambda: mx_mod._routed_swap_ab_matmul[(min(schedule.numel(), R), 2*I_dim // 128)](
                    vals, xs, td, w13_mxs, out_mx, counts, offsets, schedule, dst2src,
                    2*I_dim, H_dim, bm, 128, bk, 8, num_warps=nw, num_stages=ns, launch_pdl=mx_mod.PDL
                ), 5, 2)
                print(f"    Triton w13 BM={bm:3d} BK={bk:3d} w={nw} s={ns}: {dt:6.3f} ms ({2*R*2*I_dim*H_dim/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
            except Exception as e:
                print(f"    Triton w13 BM={bm:3d} BK={bk:3d} w={nw} s={ns}: ERR {str(e)[:100]}", flush=True)

print("\n=== 3. Inspect CuTeDSL tTR_rAcc shape for BF16-scaled epilogue ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
g_test = nvfp4_mod._RoutedSwapGemm(E, 2304, 2304, "sm_100")
print("  epi_tile check: mma_tiler_mn=", g_test.gemm.mma_tiler_mn, "c_layout/acc_dtype=", g_test.gemm.acc_dtype, flush=True)
# Check lines 415..450 of inkling2_cute_grouped_nvfp4.py
ls = inspect.getsource(nvfp4_mod).splitlines()
for i in range(415, 455):
    print(f"  {i+1}: {ls[i]}", flush=True)
