#!/usr/bin/env python3
"""15-second Thor sm_110a 8K prefill mystery-solver:
1. Check inkling2_linear (uses_k_groups) vs cuBLAS F.linear at M=8192!
2. Inspect Inkling2DecoderLayer / Inkling2MLP / Inkling2Attention to account for ALL 48 layers!
3. Check sheared_rel_bias timing vs torch.einsum + FA4 ShearingBias at 8K!
4. Inspect flash_fwd_sm100.py rel_bias code + inkling2_cute_grouped_nvfp4.py epi_tile!
"""
import inspect, time, torch
import torch.nn.functional as F
import inkling_thor; inkling_thor.install()

device = torch.device("cuda")
def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

print("=== 1. Inspect inkling2_linear & benchmark at M=8192 vs cuBLAS ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_linear as lin_mod
print(inspect.getsource(lin_mod)[:2200], flush=True)
for name, M, N, K in (("qkvr_8k", 8192, 8600, 2304), ("qkvr_24k", 24576, 8600, 2304), ("wo_ud_8k", 8192, 2304, 3072), ("dense_8k", 8192, 2304, 2304)):
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    t_cub = bench(lambda: F.linear(x, w), 8, 2)
    tf_cub = 2*M*N*K/(t_cub*1e-3)/1e12
    try:
        t_kg = bench(lambda: lin_mod.k_groups_linear(x, w), 8, 2) if hasattr(lin_mod, "k_groups_linear") else -1
    except Exception as e:
        t_kg = -1
        print(f"  k_groups err: {e}", flush=True)
    # Also check what function inkling2_linear exposes!
    print(f"  {name:10s}: cuBLAS={t_cub:6.3f} ms ({tf_cub:5.1f} TF/s)", flush=True)
print("  lin_mod exports:", [k for k in dir(lin_mod) if not k.startswith("__")], flush=True)
# Benchmark whatever linear function lin_mod exports!
for fn_name in ("bf16_linear", "linear", "matmul", "gemm", "apply_k_groups", "k_grouped_linear"):
    fn = getattr(lin_mod, fn_name, None)
    if callable(fn):
        print(f"  found {fn_name}: {inspect.signature(fn)}", flush=True)

print("\n=== 2. Check sheared_rel_bias vs einsum+ShearingBias at 8K ===", flush=True)
from inkling_prefill import bias_layout
from sglang.kernels.ops.attention.flash_attn.cute import interface as fa4_iface
import sglang.kernels.ops.attention.flash_attention_v4 as fa4_mod
T = 8192; H = 24; KVH = 8; D = 128
r = torch.randn(T, H, 16, dtype=torch.bfloat16, device=device)
proj = torch.randn(16, 1024, dtype=torch.bfloat16, device=device)
cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
seq_k = torch.tensor([T], dtype=torch.int32, device=device)
t_sh_swa = bench(lambda: bias_layout.sheared_rel_bias(r, proj, cu_q, seq_k, True, 1023, empty=fa4_iface._shear_bias_empty, tile_m=128), 8, 2)
t_sh_glb = bench(lambda: bias_layout.sheared_rel_bias(r, proj, cu_q, seq_k, False, 0, empty=fa4_iface._shear_bias_empty, tile_m=128), 8, 2)
t_ein = bench(lambda: torch.einsum("thd,de->the", r, proj), 8, 2)
print(f"  8K sheared_rel_bias: SWA={t_sh_swa:.3f} ms, Global={t_sh_glb:.3f} ms | torch.einsum={t_ein:.3f} ms", flush=True)
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=device)
k = torch.randn(64, 128, KVH, D, dtype=torch.bfloat16, device=device)
v = torch.randn(64, 128, KVH, D, dtype=torch.bfloat16, device=device)
pt = torch.arange(64, dtype=torch.int32, device=device).view(1, 64)
out = torch.empty((T, H, D), dtype=torch.float32, device=device)
sh_swa = bias_layout.sheared_rel_bias(r, proj, cu_q, seq_k, True, 1023, empty=fa4_iface._shear_bias_empty, tile_m=128)
t_fa4_swa_pre = bench(lambda: fa4_mod.flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T, max_seqlen_k=T, page_table=pt, softmax_scale=D**-0.5, causal=True, window_size=(1023,0), pack_gqa=False, rel_bias=sh_swa[:T], rel_bias_presheared=True, return_softmax_lse=True, out=out), 8, 2)
rel_raw = torch.einsum("thd,de->the", r, proj)
t_fa4_swa_raw = bench(lambda: fa4_mod.flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu_q, seqused_k=seq_k, max_seqlen_q=T, max_seqlen_k=T, page_table=pt, softmax_scale=D**-0.5, causal=True, window_size=(1023,0), pack_gqa=False, rel_bias=rel_raw, rel_bias_presheared=False, return_softmax_lse=True, out=out), 8, 2)
print(f"  8K SWA FA4: presheared={t_fa4_swa_pre:.3f} (+shear={t_sh_swa+t_fa4_swa_pre:.3f}) | stock_raw={t_fa4_swa_raw:.3f} (+einsum={t_ein+t_fa4_swa_raw:.3f})", flush=True)

print("\n=== 3. Check inkling2_cute_grouped_nvfp4 epi_tile lines 415..455 ===", flush=True)
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
ls = inspect.getsource(nvfp4_mod).splitlines()
for i in range(415, 455):
    print(f"  {i+1}: {ls[i]}", flush=True)

print("\n=== 4. Check flash_fwd_sm100.py rel_bias usage ===", flush=True)
import sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm100 as fa100
fl = inspect.getsource(fa100).splitlines()
print(f"  flash_fwd_sm100 total lines: {len(fl)}", flush=True)
for i, l in enumerate(fl, 1):
    if "bias" in l.lower() or "rel_" in l.lower():
        print(f"  {i}: {l}", flush=True)
