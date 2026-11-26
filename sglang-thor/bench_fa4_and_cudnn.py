#!/usr/bin/env python3
"""Benchmark Thor sm_110a tcgen05 FA4 (pack_gqa=False!) + cuDNN BF16 NVFP4 MoE + Humming NVFP4/MXFP8 MoE."""
import json, time, torch, flashinfer

device = torch.device("cuda")

print("=== 1. FA4 tcgen05 (pack_gqa=False) with rel_bias & presheared ===", flush=True)
from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
for T, seqk, label, wsize in (
    (8192, 8192, "SWA-1024 8K", (1023, 0)),
    (8192, 8192, "Global 8K@8K", (-1, -1)),
    (8192, 32768, "Global 8K@32K", (-1, -1)),
    (8192, 131072, "Global 8K@128K", (-1, -1)),
):
    pages = seqk // 128
    q = torch.randn(T, 24, 128, dtype=torch.bfloat16, device=device)
    kc = torch.randn(pages, 128, 8, 128, dtype=torch.bfloat16, device=device)
    vc = torch.randn(pages, 128, 8, 128, dtype=torch.bfloat16, device=device)
    pt = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    seq_k = torch.tensor([seqk], dtype=torch.int32, device=device)
    rel_bias = torch.randn(T, 24, 1024, dtype=torch.bfloat16, device=device)
    rel_pre = torch.randn(T, 24, 1280, dtype=torch.bfloat16, device=device)
    out = torch.empty(T, 24, 128, dtype=torch.float32, device=device)

    for mode, rb, presh in (("no_bias", None, False), ("stock_bias", rel_bias, False), ("presheared", rel_pre, True)):
        try:
            for _ in range(2):
                flash_attn_varlen_func(
                    q=q, k=kc, v=vc, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T,
                    page_table=pt, softmax_scale=128**-0.5, causal=True, window_size=wsize,
                    pack_gqa=False, rel_bias=rb, rel_bias_presheared=presh,
                    return_softmax_lse=True, out=out,
                )
            torch.cuda.synchronize()
            iters = 10 if seqk <= 32768 else 4
            t0 = time.perf_counter()
            for _ in range(iters):
                flash_attn_varlen_func(
                    q=q, k=kc, v=vc, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T,
                    page_table=pt, softmax_scale=128**-0.5, causal=True, window_size=wsize,
                    pack_gqa=False, rel_bias=rb, rel_bias_presheared=presh,
                    return_softmax_lse=True, out=out,
                )
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters * 1000
            mult = 40 if wsize[0] >= 0 else 8
            print(f"  FA4 tcgen05 {label:16s} {mode:11s}: {dt:6.3f} ms  | x{mult:2d} = {dt*mult:6.1f} ms", flush=True)
        except Exception as e:
            print(f"  FA4 tcgen05 {label:16s} {mode:11s}: ERR {str(e)[:120]}", flush=True)

print("\n=== 2. cuDNN grouped_mm_fp4 exactness check (linear fp4_quantize vs expert-padded) ===", flush=True)
E, N, K = 128, 2304, 2304
T = 16
R = T * 8
x_rows = torch.randn(R, K, dtype=torch.bfloat16, device=device)
w_bf16 = torch.randn(E, N, K, dtype=torch.bfloat16, device=device)
# Quantize x linearly with flashinfer.fp4_quantize vs per-expert!
counts = torch.full((E,), R // E, dtype=torch.int32, device=device)
m_indptr = torch.zeros(E + 1, dtype=torch.int32, device=device)
m_indptr[1:] = torch.cumsum(counts, 0)

# Test per-token quantization with flashinfer.fp4_quantize (swizzled!)
gs_a = torch.tensor(1.0, dtype=torch.float32, device=device)
a_fp4, a_sf = flashinfer.fp4_quantize(x_rows, gs_a, is_sf_swizzled_layout=True)
# Quantize each expert's weights with flashinfer.fp4_quantize
b_fp4_list, b_sf_list = [], []
for e in range(E):
    bf, bs = flashinfer.fp4_quantize(w_bf16[e], gs_a, is_sf_swizzled_layout=True)
    b_fp4_list.append(bf)
    b_sf_list.append(bs)
b_fp4 = torch.stack(b_fp4_list, 0)
b_sf = torch.stack(b_sf_list, 0)
print(f"a_fp4={tuple(a_fp4.shape)} a_sf={tuple(a_sf.shape)} b_fp4={tuple(b_fp4.shape)} b_sf={tuple(b_sf.shape)}")
try:
    out_cd = flashinfer.grouped_mm_fp4(
        a_fp4, b_fp4, a_sf.view(torch.float8_e4m3fn), b_sf.view(torch.float8_e4m3fn),
        m_indptr, out_dtype=torch.bfloat16, block_size=16, backend="cudnn"
    )
    # Reference BF16 matmul per expert
    ref = torch.empty(R, N, dtype=torch.float32, device=device)
    for e in range(E):
        s, t = int(m_indptr[e]), int(m_indptr[e+1])
        if t > s:
            ref[s:t] = (x_rows[s:t].float() @ w_bf16[e].float().T)
    cos = torch.nn.functional.cosine_similarity(out_cd.float().flatten(), ref.flatten(), dim=0).item()
    rel = (out_cd.float() - ref).abs().mean().item() / ref.abs().mean().item()
    print(f"cuDNN linear-swizzled a_sf vs BF16 ref: cos={cos:.6f} mean_rel_err={rel:.4f}")
except Exception as e:
    print("cuDNN linear-swizzled ERR:", e)
