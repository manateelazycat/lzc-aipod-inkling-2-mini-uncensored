#!/usr/bin/env python3
"""Verify exactness & speed of cuDNN grouped_mm_fp4 vs stock CuTeDSL NVFP4 MoE on Thor sm_110a."""
import time, torch, flashinfer
import inkling_thor; inkling_thor.install()
from sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 import routed_swap_matmul
from sglang.kernels.ops.moe.inkling2_moe import _sm_count, routed_quant_module, routed_rows, unweighted_post_reorder
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import (
    compute_grouped_gemm_metadata, compute_expert_block_metadata, get_src2dst
)

device = torch.device("cuda")
E, N, K = 128, 2304, 2304
sm_count = _sm_count(device)

# Real random NVFP4 weights & swizzled scales
w13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
w13_s_flat = torch.randint(0x28, 0x48, (E, ((N + 127) // 128 * 128) * (K // 16)), dtype=torch.uint8, device=device)
w13_s_3d = w13_s_flat.view(E, (N + 127) // 128 * 128, K // 16).view(torch.float8_e4m3fn)

w2 = torch.randint(0, 256, (E, K, (N // 2) // 2), dtype=torch.uint8, device=device)
w2_s_flat = torch.randint(0x28, 0x48, (E, ((K + 127) // 128 * 128) * ((N // 2) // 16)), dtype=torch.uint8, device=device)
w2_s_3d = w2_s_flat.view(E, (K + 127) // 128 * 128, (N // 2) // 16).view(torch.float8_e4m3fn)

w13_amax = torch.ones(E, dtype=torch.float32, device=device) * 2.0
w2_amax = torch.ones(E, dtype=torch.float32, device=device) * 2.0
denom = torch.tensor(float((6 * 448) ** 2), dtype=torch.float32, device=device)

# Check exactness at T=16 (128 routed rows)
T = 16
x = torch.randn(T, K, dtype=torch.bfloat16, device=device)
ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(
    ids.flatten(), weights.flatten(), 0, E, E
)
rows = dst2src.numel()
scale_rows = (rows + 127 * E + 127) // 128 * 128
x_scales = torch.empty(scale_rows * (K // 16), dtype=torch.uint8, device=device)
values = torch.empty((rows, K // 2), dtype=torch.uint8, device=device)
amax = torch.empty(rows, dtype=torch.float32, device=device)
routed_quant_module(K).quantize(x, dst2src, values, x_scales, amax, offsets, 8, sm_count)

out_ref = torch.empty((rows, N), dtype=torch.float32, device=device)
routed_swap_matmul(values, x_scales, w13, w13_s_flat, counts, offsets, schedule, out_ref)

print("ref stats:", out_ref.abs().mean().item(), out_ref.abs().max().item())
# Test cudnn grouped_mm_fp4 with x_scales reshaped (per-expert 128-row padded vs linear)
for label, sa in (
    ("padded_per_expert_x_scales", x_scales.view(scale_rows, K // 16).view(torch.float8_e4m3fn)),
):
    for odt in (torch.float32, torch.bfloat16):
        try:
            out_cd = flashinfer.grouped_mm_fp4(
                values, w13, sa, w13_s_3d, offsets, out_dtype=odt, block_size=16, backend="cudnn"
            )
            diff = (out_cd.float() - out_ref).abs()
            rel = diff.max().item() / max(out_ref.abs().max().item(), 1e-6)
            exact_ratio = (diff < 1e-2).float().mean().item()
            print(f"cudnn {label} out={odt}: max_abs={diff.max().item():.4f} rel={rel:.6f} match<1e-2={exact_ratio*100:.2f}%")
        except Exception as e:
            print(f"cudnn {label} out={odt}: ERR {e}")

# Also test FlashInfer fp4_quantize (non-expert-padded) + cudnn!
print("\n=== Speed comparison: FULL NVFP4 MoE layer with cuDNN (FP32 vs BF16 out) ===", flush=True)
for T in (4, 8, 32, 64, 8192):
    x = torch.randn(T, K, dtype=torch.bfloat16, device=device)
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if T * 8 <= 4096:
        src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(
            ids.flatten(), weights.flatten(), 0, E, E
        )
    else:
        sorted_ids, dst2src = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        dst2src = dst2src.int()
        src2dst = get_src2dst(dst2src)
        counts, offsets, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        gammas = weights.flatten()[dst2src]
        _, schedule = compute_expert_block_metadata(counts, ids.numel(), block_size_m=128)
    rows = dst2src.numel()
    sr1 = (rows + 127 * E + 127) // 128 * 128
    xs1 = torch.empty(sr1 * (K // 16), dtype=torch.uint8, device=device)
    v1 = torch.empty((rows, K // 2), dtype=torch.uint8, device=device)
    am1 = torch.empty(rows, dtype=torch.float32, device=device)
    xs2 = torch.empty(sr1 * ((N // 2) // 16), dtype=torch.uint8, device=device)
    v2 = torch.empty((rows, (N // 2) // 2), dtype=torch.uint8, device=device)
    am2 = torch.empty(rows, dtype=torch.float32, device=device)
    q1_mod = routed_quant_module(K)
    q2_mod = routed_quant_module(N // 2)

    def run_cudnn_full():
        q1_mod.quantize(x, dst2src, v1, xs1, am1, offsets, 8, sm_count)
        acc1 = flashinfer.grouped_mm_fp4(
            v1, w13, xs1.view(sr1, K // 16).view(torch.float8_e4m3fn), w13_s_3d,
            offsets, out_dtype=torch.float32, block_size=16, backend="cudnn"
        )
        q2_mod.swiglu_quantize(acc1, am1, w13_amax, denom, gammas, v2, xs2, am2, offsets, 7.0, 7.0, sm_count)
        acc2 = flashinfer.grouped_mm_fp4(
            v2, w2, xs2.view(sr1, (N // 2) // 16).view(torch.float8_e4m3fn), w2_s_3d,
            offsets, out_dtype=torch.float32, block_size=16, backend="cudnn"
        )
        down = routed_rows(acc2, offsets, out_dtype=torch.bfloat16, nvfp4_scales=(am2, w2_amax, denom))
        return unweighted_post_reorder(down, src2dst, 8)

    for _ in range(3): run_cudnn_full()
    torch.cuda.synchronize()
    iters = 15 if T < 1000 else 5
    t0 = time.perf_counter()
    for _ in range(iters): run_cudnn_full()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1000
    print(f"  FULL cuDNN NVFP4 MoE T={T:4d}: {dt:7.3f} ms  | x44 layers = {dt*44:7.1f} ms", flush=True)
