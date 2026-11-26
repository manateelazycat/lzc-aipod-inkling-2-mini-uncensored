#!/usr/bin/env python3
"""Benchmark Humming NVFP4 and MXFP8 MoE across T=4, 8, 32, 64, 8192 on Thor sm_110a."""
import json, time, torch
from vllm.utils.humming import (
    GemmType, HummingInputSchema, ModeloptNvfp4WeightSchema, ModeloptMxfp8WeightSchema,
    get_heuristics_config, prepare_and_transform_humming_tensors, humming_forward
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

device = "cuda"
E = 128
locks = torch.zeros(2048, dtype=torch.int32, device=device)

for label, N, K, nvfp4 in (
    ("NVFP4 w13", 2304, 2304, True),
    ("NVFP4 w2 ", 2304, 1152, True),
    ("MXFP8 w13", 2304, 2304, False),
    ("MXFP8 w2 ", 2304, 1152, False),
):
    if nvfp4:
        w = torch.randint(0, 255, (E, N, K // 2), dtype=torch.uint8, device=device)
        ws = torch.ones((E, N, K // 16), dtype=torch.float8_e4m3fn, device=device)
        ws2 = torch.ones((E,), dtype=torch.float32, device=device)
        schema, tensors = ModeloptNvfp4WeightSchema().convert_humming(
            tensors={"weight": w, "weight_scale": ws, "weight_scale_2": ws2},
            shape_n_stacks=[N], shape_k_stacks=[K], param_dtype=torch.bfloat16, num_experts=E,
        )
    else:
        w = torch.randn((E, N, K), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
        ws = torch.full((E, N, K // 32), 127, dtype=torch.uint8, device=device)
        schema, tensors = ModeloptMxfp8WeightSchema().convert_humming(
            tensors={"weight": w, "weight_scale": ws},
            shape_n_stacks=[N], shape_k_stacks=[K], param_dtype=torch.bfloat16, num_experts=E,
        )
    cfg, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors, shape_n=N, shape_k=K, pad_n_to_multiple=256, pad_k_to_multiple=128,
        input_schema=HummingInputSchema(), weight_schema=schema, num_experts=E,
        torch_dtype=torch.bfloat16, device=device,
    )
    tuning = get_heuristics_config(layer_config=cfg, use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.INDEXED)
    c_cfg = json.dumps({"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": GemmType.INDEXED.value})
    t_str = json.dumps(tuning)
    print(f"=== {label} (N={N}, K={K}) ===", flush=True)
    for T in (4, 8, 32, 64, 8192):
        m_eff = T * 8
        kc = next((c for lo, hi, c in tuning if lo <= m_eff < hi), tuning[-1][2])
        bm = kc["block_shape"][0]
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device)
        ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
        sorted_ids, expert_ids, num_padded = moe_align_block_size(ids, bm, E, ignore_invalid_experts=True)[:3]
        out = torch.empty((T * 8, N), dtype=torch.bfloat16, device=device)
        for _ in range(3):
            humming_forward(cfg, inputs=x, weight=tensors["weight"], weight_scale=tensors["weight_scale"],
                weight_scale_2=tensors.get("weight_scale_2"), outputs=out, locks=locks,
                sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=num_padded,
                top_k=8, valid_shape_m=T * 8, compute_config=c_cfg, tuning_config=t_str)
        torch.cuda.synchronize()
        iters = 20 if T < 1000 else 6
        t0 = time.perf_counter()
        for _ in range(iters):
            humming_forward(cfg, inputs=x, weight=tensors["weight"], weight_scale=tensors["weight_scale"],
                weight_scale_2=tensors.get("weight_scale_2"), outputs=out, locks=locks,
                sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=num_padded,
                top_k=8, valid_shape_m=T * 8, compute_config=c_cfg, tuning_config=t_str)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1000
        flops = 2.0 * (T * 8) * N * K
        print(f"  T={T:4d} (bm={bm:3d}): {dt:6.3f} ms ({flops/(dt*1e-3)/1e12:5.1f} TF/s)", flush=True)
