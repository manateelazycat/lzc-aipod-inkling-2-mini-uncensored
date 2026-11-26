#!/usr/bin/env python3
"""Shootout on Thor sm_110a:
1. cuDNN grouped_mm_fp4 exactness (proper scales) & speed (BF16 out)
2. humming_kernels NVFP4 & MXFP8 speed at T=4, 8, 32, 64, 8192
"""
import inspect, time, torch, flashinfer, humming
from humming.ops.weight import convert_weight, pack_weight
from humming.ops.gemm import humming_gemm

device = torch.device("cuda")
E, N, K = 128, 2304, 2304

print("=== 1. Inspect _run_cudnn_moe_block_scale_grouped_gemm_fp4 ===", flush=True)
import flashinfer.gemm.gemm_base as gb
if hasattr(gb, "_run_cudnn_moe_block_scale_grouped_gemm_fp4"):
    print(inspect.getsource(gb._run_cudnn_moe_block_scale_grouped_gemm_fp4)[:1800], flush=True)

print("\n=== 2. cuDNN grouped_mm_fp4 exactness check (proper global_scale & b_sf) ===", flush=True)
T = 16; R = T * 8
x_rows = torch.randn(R, K, dtype=torch.bfloat16, device=device) * 0.5
w_bf16 = torch.randn(E, N, K, dtype=torch.bfloat16, device=device) * 0.5
counts = torch.full((E,), R // E, dtype=torch.int32, device=device)
m_indptr = torch.zeros(E + 1, dtype=torch.int32, device=device)
m_indptr[1:] = torch.cumsum(counts, 0)
gs_a = (448.0 * 6.0 / x_rows.abs().max().float()).to(device)
a_fp4, a_sf = flashinfer.fp4_quantize(x_rows, gs_a, is_sf_swizzled_layout=True)
gs_b = (448.0 * 6.0 / w_bf16.abs().max().float()).to(device)
b_fp4_l, b_sf_l = [], []
for e in range(E):
    bf, bs = flashinfer.fp4_quantize(w_bf16[e], gs_b, is_sf_swizzled_layout=True)
    b_fp4_l.append(bf); b_sf_l.append(bs)
b_fp4 = torch.stack(b_fp4_l, 0)
b_sf = torch.stack(b_sf_l, 0)
alpha = (1.0 / (gs_a * gs_b)).reshape(1)
out_cd = flashinfer.grouped_mm_fp4(
    a_fp4, b_fp4, a_sf.view(torch.float8_e4m3fn), b_sf.view(torch.float8_e4m3fn),
    m_indptr, alpha=alpha, out_dtype=torch.bfloat16, block_size=16, backend="cudnn"
)
ref = torch.empty(R, N, dtype=torch.float32, device=device)
for e in range(E):
    s, t = int(m_indptr[e]), int(m_indptr[e+1])
    ref[s:t] = x_rows[s:t].float() @ w_bf16[e].float().T
print("out_cd finite:", torch.isfinite(out_cd).all().item(), "absmean:", out_cd.float().abs().mean().item(), "ref absmean:", ref.abs().mean().item())
if torch.isfinite(out_cd).all():
    cos = torch.nn.functional.cosine_similarity(out_cd.float().flatten(), ref.flatten(), dim=0).item()
    rel = (out_cd.float() - ref).abs().mean().item() / ref.abs().mean().item()
    print(f"cuDNN EXACTNESS (uniform R=128): cos={cos:.6f} mean_rel_err={rel:.4f}")

# Test NON-UNIFORM expert counts (like real routing!)
ids = torch.randint(0, E, (R,), dtype=torch.int32, device=device)
counts_nu = torch.bincount(ids, minlength=E).to(torch.int32)
m_indptr_nu = torch.zeros(E + 1, dtype=torch.int32, device=device)
m_indptr_nu[1:] = torch.cumsum(counts_nu, 0)
out_nu = flashinfer.grouped_mm_fp4(
    a_fp4, b_fp4, a_sf.view(torch.float8_e4m3fn), b_sf.view(torch.float8_e4m3fn),
    m_indptr_nu, alpha=alpha, out_dtype=torch.bfloat16, block_size=16, backend="cudnn"
)
ref_nu = torch.empty(R, N, dtype=torch.float32, device=device)
for e in range(E):
    s, t = int(m_indptr_nu[e]), int(m_indptr_nu[e+1])
    if t > s:
        ref_nu[s:t] = x_rows[s:t].float() @ w_bf16[e].float().T
cos_nu = torch.nn.functional.cosine_similarity(out_nu.float().flatten(), ref_nu.flatten(), dim=0).item()
rel_nu = (out_nu.float() - ref_nu).abs().mean().item() / ref_nu.abs().mean().item()
print(f"cuDNN EXACTNESS (non-uniform R=128): cos={cos_nu:.6f} mean_rel_err={rel_nu:.4f}")

print("\n=== 3. Inspect humming_gemm signature ===", flush=True)
print(inspect.getsource(humming_gemm)[:2000], flush=True)
