#!/usr/bin/env python3
"""End-to-end exactness & full-layer speed verification of Thor R3 BF16-scaled NVFP4 MoE pipeline!"""
import time, types, torch
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
from inkling_thor.moe_thor import _routed_partial_bf16

device = torch.device("cuda")
E, H, I = 128, 2304, 1152
torch.manual_seed(7)

# Mock an Inkling2Experts object with realistic NVFP4 weights
exp = types.SimpleNamespace(
    w13_weight=torch.randint(0, 256, (E, 2*I, H // 2), dtype=torch.uint8, device=device),
    w13_scale=torch.randint(0x28, 0x3e, (E, (2*I) * (H // 16)), dtype=torch.uint8, device=device),
    w13_amax=torch.rand((E,), dtype=torch.float32, device=device) * 0.5 + 0.1,
    w13_outer_scale_denominator=torch.tensor(6.0 * 448.0, dtype=torch.float32, device=device),
    w2_weight=torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device),
    w2_scale=torch.randint(0x28, 0x3e, (E, H * (I // 16)), dtype=torch.uint8, device=device),
    w2_amax=torch.rand((E,), dtype=torch.float32, device=device) * 0.5 + 0.1,
    w2_outer_scale_denominator=torch.tensor(6.0 * 448.0, dtype=torch.float32, device=device),
    gate_cap=10.0,
    up_cap=10.0,
)
orig_nvfp4 = moe_cls_mod.Inkling2Experts._nvfp4_routed.__wrapped__
fast_nvfp4 = moe_cls_mod.Inkling2Experts._nvfp4_routed
orig_rp = moe_cls_mod.routed_partial.__wrapped__

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

for T in (4, 8, 64, 512, 8192):
    R = T * 8
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.3
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.softmax(torch.randn(T, 8, dtype=torch.float32, device=device), dim=-1)
    if R <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        s_ids, dst2src_l = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src_l.to(torch.int32)
        src2dst = torch.argsort(dst2src_l).to(torch.int32)
        gammas = weights.flatten()[dst2src_l]
        counts, offsets, _, _ = compute_grouped_gemm_metadata(s_ids, E, block_size_m=128)
        _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)

    def run_stock():
        acc, sc = orig_nvfp4(exp, x, dst2src, 8, gammas, counts, offsets, schedule)
        return orig_rp(acc, offsets, src2dst, 8, nvfp4_scales=sc).to(torch.bfloat16)

    def run_fast():
        down, sc = fast_nvfp4(exp, x, dst2src, 8, gammas, counts, offsets, schedule)
        return _routed_partial_bf16(down, offsets, src2dst, 8, nvfp4_scales=sc)

    y_st = run_stock()
    y_fa = run_fast()
    torch.cuda.synchronize()
    cos = F.cosine_similarity(y_st.float().flatten(), y_fa.float().flatten(), dim=0).item()
    max_e = (y_st.float() - y_fa.float()).abs().max().item()
    bit_eq = (y_st.view(torch.int16) == y_fa.view(torch.int16)).float().mean().item() * 100
    iters = 20 if T < 500 else 6
    t_st = bench(run_stock, iters)
    t_fa = bench(run_fast, iters)
    print(f"T={T:4d}: stock={t_st:6.3f} ms -> R3_BF16={t_fa:6.3f} ms | SAVED={t_st-t_fa:6.3f} ms (x44={(t_st-t_fa)*44:6.1f} ms) | cos={cos:.6f} max_err={max_e:.3e} bit_eq={bit_eq:.2f}%", flush=True)
