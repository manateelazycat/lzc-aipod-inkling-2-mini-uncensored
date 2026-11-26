#!/usr/bin/env python3
"""Benchmark Thor sm_110a tcgen05 FA4 (with rel_bias & presheared) vs inkling_attn at 8K/32K."""
import time, torch
from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

device = torch.device("cuda")
for T, label, wsize in (
    (8192, "SWA-1024 8K", (1023, 0)),
    (8192, "Global-8K 8K", (-1, -1)),
    (8192, "Global-8K @32Kctx", (-1, -1)),
):
    seqk = 32768 if "32K" in label else T
    pages = seqk // 128
    q = torch.randn(T, 24, 128, dtype=torch.bfloat16, device=device)
    kc = torch.randn(pages, 128, 8, 128, dtype=torch.bfloat16, device=device)
    vc = torch.randn(pages, 128, 8, 128, dtype=torch.bfloat16, device=device)
    pt = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    seq_k = torch.tensor([seqk], dtype=torch.int32, device=device)
    rel_bias = torch.randn(T, 24, 1024, dtype=torch.bfloat16, device=device)
    # Presheared shape: [T_padded, 24, 1024+256]
    rel_pre = torch.randn(T, 24, 1280, dtype=torch.bfloat16, device=device)
    out = torch.empty(T, 24, 128, dtype=torch.float32, device=device)

    for mode, rb, presh in (("no_bias", None, False), ("stock_bias", rel_bias, False), ("presheared", rel_pre, True)):
        try:
            for _ in range(3):
                flash_attn_varlen_func(
                    q=q, k=kc, v=vc, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T,
                    page_table=pt, softmax_scale=128**-0.5, causal=True, window_size=wsize,
                    rel_bias=rb, rel_bias_presheared=presh, return_softmax_lse=True, out=out,
                )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                flash_attn_varlen_func(
                    q=q, k=kc, v=vc, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T,
                    page_table=pt, softmax_scale=128**-0.5, causal=True, window_size=wsize,
                    rel_bias=rb, rel_bias_presheared=presh, return_softmax_lse=True, out=out,
                )
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 10 * 1000
            mult = 40 if wsize[0] >= 0 else 8
            print(f"FA4 tcgen05 {label:18s} {mode:11s}: {dt:6.3f} ms  | x{mult:2d} = {dt*mult:6.1f} ms", flush=True)
        except Exception as e:
            print(f"FA4 tcgen05 {label:18s} {mode:11s}: ERR {str(e)[:120]}", flush=True)
