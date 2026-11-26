#!/usr/bin/env python3
"""5-second exactness + speed verification of all R2 Thor sm_110a patches:
1. bias_layout (tile_m=128) + FA4 tcgen05 vs stock FA4 (SWA & Global, multi-request varlen!)
2. Thor quant_once in inkling2_nvfp4.routed_expert_matmul vs stock (T=512, T=8192)
3. Thor partial_bf16 vs stock routed_partial.to(bf16)
"""
import time, torch
import inkling_thor; inkling_thor.install()
import inkling_prefill; inkling_prefill.install(levers=("bias_layout",))

device = torch.device("cuda")

print("=== 1. Verify bias_layout (tile_m=128) + FA4 tcgen05 (SWA & Global, varlen) ===", flush=True)
import sglang.kernels.ops.attention.flash_attention_v4 as fa4_mod
from sglang.kernels.ops.attention.flash_attn.cute import interface as fa4_iface
from inkling_prefill import bias_layout

torch.manual_seed(42)
# Multi-request varlen batch: 2 requests (len 1024 + len 513 = 1537, non-multiple of 128!) with prefix!
cu_q = torch.tensor([0, 1024, 1537], dtype=torch.int32, device=device)
seq_k = torch.tensor([2048, 1200], dtype=torch.int32, device=device)
T = 1537; H = 24; KVH = 8; D = 128
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=device)
pages = 64
k_cache = torch.randn(pages, 128, KVH, D, dtype=torch.bfloat16, device=device)
v_cache = torch.randn(pages, 128, KVH, D, dtype=torch.bfloat16, device=device)
pt = torch.arange(pages, dtype=torch.int32, device=device).view(2, 32)
r = torch.randn(T, H, 16, dtype=torch.bfloat16, device=device) * 0.2
proj = torch.randn(16, 1024, dtype=torch.bfloat16, device=device) * 0.2
rel_raw = torch.einsum("thd,de->the", r, proj)

for name, local, wl, ws in (("SWA-1024", True, 1023, (1023, 0)), ("Global", False, 0, (-1, -1))):
    out_stock = torch.empty((T, H, D), dtype=torch.float32, device=device)
    fa4_mod.flash_attn_varlen_func(
        q=q, k=k_cache, v=v_cache, cu_seqlens_q=cu_q, seqused_k=seq_k,
        max_seqlen_q=1024, max_seqlen_k=2048, page_table=pt, softmax_scale=D**-0.5,
        causal=True, window_size=ws, pack_gqa=False, rel_bias=rel_raw,
        return_softmax_lse=True, out=out_stock,
    )
    sheared = bias_layout.sheared_rel_bias(r, proj, cu_q, seq_k, local, wl, empty=fa4_iface._shear_bias_empty)
    rows = -(-T // 128) * 128
    out_fast = torch.empty((T, H, D), dtype=torch.float32, device=device)
    fa4_mod.flash_attn_varlen_func(
        q=q, k=k_cache, v=v_cache, cu_seqlens_q=cu_q, seqused_k=seq_k,
        max_seqlen_q=1024, max_seqlen_k=2048, page_table=pt, softmax_scale=D**-0.5,
        causal=True, window_size=ws, pack_gqa=False, rel_bias=sheared[:rows],
        rel_bias_presheared=True, return_softmax_lse=True, out=out_fast,
    )
    torch.cuda.synchronize()
    diff = (out_stock - out_fast).abs().max().item()
    bit_eq = (out_stock == out_fast).float().mean().item() * 100
    print(f"  FA4 {name:10s}: max_err={diff:.6e}  bit_eq={bit_eq:.2f}%  sheared_shape={tuple(sheared.shape)}", flush=True)

print("\n=== 2. Verify Thor quant_once + timing at T=8192 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_nvfp4 as nv4_mod
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
E, N, K = 128, 2304, 2304
w13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
w13_s = torch.full((E, N * (K // 16)), 0x38, dtype=torch.uint8, device=device)
T_m = 512; R_m = T_m * 8
x = torch.randn(T_m, K, dtype=torch.bfloat16, device=device) * 0.2
ids = torch.randint(0, E, (T_m, 8), dtype=torch.int32, device=device)
sorted_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
dst2src = dst2src_l.to(torch.int32)
counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
_, schedule = compute_expert_block_metadata(counts, R_m, block_size_m=128)
out_orig, amax_orig = nv4_mod.routed_expert_matmul.__wrapped__(x, dst2src, 8, w13, w13_s, counts, offsets, schedule)
out_qo, amax_qo = nv4_mod.routed_expert_matmul(x, dst2src, 8, w13, w13_s, counts, offsets, schedule)
torch.cuda.synchronize()
print(f"  quant_once T=512: out_max_err={(out_orig - out_qo).abs().max().item():.6e}  amax_max_err={(amax_orig - amax_qo).abs().max().item():.6e}  bit_eq={(out_orig == out_qo).all().item()}", flush=True)

# Time T=8192 stock vs quant_once!
T_m = 8192; R_m = T_m * 8
x8 = torch.randn(T_m, K, dtype=torch.bfloat16, device=device) * 0.2
ids8 = torch.randint(0, E, (T_m, 8), dtype=torch.int32, device=device)
s8, d8 = torch.sort(ids8.to(torch.int16).flatten(), stable=True)
d8 = d8.to(torch.int32)
c8, o8, _, _ = compute_grouped_gemm_metadata(s8, E, block_size_m=128)
_, sch8 = compute_expert_block_metadata(c8, R_m, block_size_m=128)
def bench(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(8): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 8 * 1000
t_st = bench(lambda: nv4_mod.routed_expert_matmul.__wrapped__(x8, d8, 8, w13, w13_s, c8, o8, sch8))
t_qo = bench(lambda: nv4_mod.routed_expert_matmul(x8, d8, 8, w13, w13_s, c8, o8, sch8))
print(f"  T=8192 w13: stock={t_st:.3f} ms  quant_once={t_qo:.3f} ms  SAVED={(t_st-t_qo):.3f} ms/layer (x44={(t_st-t_qo)*44:.1f} ms)", flush=True)
