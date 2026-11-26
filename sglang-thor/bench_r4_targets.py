#!/usr/bin/env python3
"""25-second surgical Thor R4 microbenchmark targeting EVERY top bottleneck from the R3 profiler:
1. Inspect Inkling2Experts._routed_output (why routed_rows_kernel + _unweighted_post_reorder = 205 ms!)
2. Benchmark bf16_swiglu_quantize_1152 grid sizing (why 4.20 ms vs 1.33 ms BW floor!)
3. Benchmark L2-cold inkling_wide vs cuBLAS for qkvr, wo_ud, lm_head at M=32, 48, 64, 96
4. Benchmark inkling_pfuse/phoist (_resnorm_kernel, _mix1_hoist_kernel) vs stock PyTorch/SGLang at 8K!
5. Benchmark humming_kernels NVFP4 & MXFP8 vs R3 at T=4, 8, 32, 64 (check if wheel is installed!)
"""
import inspect, time, torch
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod

device = torch.device("cuda")
def bench_cold(fn, flush_buf, iters=15, warm=3):
    for _ in range(warm):
        flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(ev_s, ev_e))
    return times[len(times)//2]

flush = torch.empty(40 * 1024 * 1024 // 4, dtype=torch.float32, device=device)  # 40 MB > 32 MB L2!

print("=== 1. Inspect Inkling2Experts._routed_output ===", flush=True)
print(inspect.getsource(moe_cls_mod.Inkling2Experts._routed_output), flush=True)

print("\n=== 2. L2-COLD inkling_wide vs cuBLAS at M=32, 48, 64, 96 ===", flush=True)
import inkling_pico12.ops as pico_ops, inkling_pico12.build as pico_build
import inkling_wide.ops as wide_ops, inkling_wide.build as wide_build
pico_ops.EXT = pico_build.load()
wide_ops.EXT = wide_build.load()
wide_ops.SET.sms = 20
for name, kind, Np, Kp, odt in (("qkvr", "qkvr", 8600, 2304, torch.bfloat16), ("wo_ud", "wo", 2304, 3072, torch.bfloat16), ("lm_head", "head", 201024, 2304, torch.float32)):
    w = torch.randn(Np, Kp, dtype=torch.bfloat16, device=device)
    pack = pico_ops.encode(w, name)
    entry = wide_ops.make(w, name, kind, pack)
    wide_ops.ensure_workspace([entry], 1, 96, device, grow=True)
    print(f"  -- L2-COLD {name} ({Np}x{Kp}) --", flush=True)
    for M in (32, 48, 64, 96):
        x = torch.randn(M, Kp, dtype=torch.bfloat16, device=device)
        o = torch.empty(M, Np, dtype=odt, device=device)
        dt_w = bench_cold(lambda: wide_ops.linear(x, entry, odt, o), flush, 12, 2) * 1000
        dt_c = bench_cold(lambda: F.linear(x, w), flush, 12, 2) * 1000
        print(f"    M={M:3d}: wide={dt_w:7.1f}us  cuBLAS={dt_c:7.1f}us  -> {'WIDE' if dt_w < dt_c else 'cuBLAS'}", flush=True)

print("\n=== 3. Benchmark bf16_swiglu_quantize_1152 at T=8192 with different sm_count multipliers ===", flush=True)
from inkling_thor import bf16_swiglu_build
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata
ext = bf16_swiglu_build.load()
E, I = 128, 1152
T = 8192; R = T * 8
ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
s_ids, _ = torch.sort(ids.to(torch.int16).flatten(), stable=True)
counts, offsets, _, _ = compute_grouped_gemm_metadata(s_ids, E, block_size_m=128)
srows = (R + 127 * E + 127) // 128 * 128
acc_bf = torch.randn((R, 2*I), dtype=torch.bfloat16, device=device)
gammas = torch.ones((R,), dtype=torch.float32, device=device) / 8.0
vals = torch.empty((R, I // 2), dtype=torch.uint8, device=device)
xs = torch.empty(srows * (I // 16), dtype=torch.uint8, device=device)
amax = torch.empty((R,), dtype=torch.float32, device=device)
for fake_sm in (20, 40, 80, 160, 512, 2048, 16384):
    dt = bench_cold(lambda: ext.bf16_swiglu_quantize_1152(acc_bf, gammas, vals, xs, amax, offsets, 10.0, 10.0, fake_sm), flush, 8, 2)
    print(f"  bf16_swiglu_quantize (blocks={min(R, fake_sm*4):5d}): {dt:.3f} ms (x44={dt*44:.1f} ms)", flush=True)

print("\n=== 4. Benchmark routed_partial_bf16 vs routed_rows + _unweighted_post_reorder at T=8192 ===", flush=True)
from inkling_thor.moe_thor import _routed_partial_bf16
down_bf = torch.randn((R, 2304), dtype=torch.bfloat16, device=device)
src2dst = torch.randperm(R, dtype=torch.int32, device=device)
dt_rp = bench_cold(lambda: _routed_partial_bf16(down_bf, offsets, src2dst, 8, nvfp4_scales=None), flush, 8, 2)
print(f"  _routed_partial_bf16 (SCALED=False, BF16 in, T=8192): {dt_rp:.3f} ms (x48={dt_rp*48:.1f} ms vs R3 205.0 ms!)", flush=True)

print("\n=== 5. Check _resnorm_kernel & _mix1_hoist_kernel vs stock at T=8192 ===", flush=True)
import inkling_pfuse.kernels as pf_k
import inkling_phoist.kernels as ph_k
print("pfuse kernels:", [k for k in dir(pf_k) if "resnorm" in k or "mix" in k or "loop" in k], flush=True)
print("phoist kernels:", [k for k in dir(ph_k) if "hoist" in k or "bank" in k or "stats" in k or "down" in k], flush=True)
