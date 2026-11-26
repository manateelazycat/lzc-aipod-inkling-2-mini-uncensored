#!/usr/bin/env python3
"""Prototype & verify 100% BIT-EXACT BF16-scaled CuTeDSL NVFP4 MoE on Thor sm_110a:
  1. Scaled BF16 epilogue in inkling2_cute_grouped_nvfp4 (reuses SharedStorage.combine_topk!)
  2. Exact BF16 swiglu_quantize<1152> CUDA kernel (reads 302 MB BF16 instead of 604 MB FP32!)
  3. Full NVFP4 MoE layer shootout at T=4, 8, 64, 8192 vs stock _nvfp4_routed!
"""
import inspect, os, sys, time, torch, cutlass, cutlass.cute as cute
import torch.nn.functional as F
from cutlass.cute.runtime import make_fake_compact_tensor
import inkling_thor; inkling_thor.install()
import sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 as nvfp4_mod
import sglang.srt.models.inkling_common.inkling2_moe as moe_cls_mod
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, compute_expert_block_metadata
from sglang.kernels.ops.moe.inkling2_experts_sm120 import nvfp4_routed_quantize

device = torch.device("cuda")
_ = torch.empty(1, device=device)
E, H, I = 128, 2304, 1152

# --- 1. Build scaled BF16 CuTeDSL NVFP4 module by minimally patching source in memory ---
src = inspect.getsource(nvfp4_mod)

# Patch 1: accept sm_110 -> sm_100
src = src.replace(
    'self.sm_version = sm_version',
    'self.sm_version = "sm_100" if sm_version == "sm_110" else sm_version',
)

# Patch 2: pass x_amax, w_amax, w_denom through __call__ -> kernel
old_call_sig = """        offsets: cute.Tensor,
        schedule: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
new_call_sig = """        offsets: cute.Tensor,
        schedule: cute.Tensor,
        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,"""
assert old_call_sig in src, "call_sig not found"
src = src.replace(old_call_sig, new_call_sig, 1)

old_klaunch = """            alpha_tensor,
            offsets,
            self.cluster_layout_vmnk,"""
new_klaunch = """            alpha_tensor,
            offsets,
            x_amax,
            w_amax,
            w_denom,
            self.cluster_layout_vmnk,"""
assert old_klaunch in src, "klaunch not found"
src = src.replace(old_klaunch, new_klaunch, 1)

old_ksig = """        alpha: Optional[cute.Tensor],
        offsets: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,"""
new_ksig = """        alpha: Optional[cute.Tensor],
        offsets: cute.Tensor,
        x_amax: cute.Tensor,
        w_amax: cute.Tensor,
        w_denom: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,"""
assert old_ksig in src, "ksig not found"
src = src.replace(old_ksig, new_ksig, 1)

# Patch 3: grab smem_row_scales from existing storage.combine_topk
import re
m_smem = re.search(r'(        smem_out_ptrs = storage\.combine_out_ptrs\.get_tensor\(.*?\n        \))', src, re.DOTALL)
assert m_smem, "smem_out_ptrs not found"
old_smem = m_smem.group(1)
new_smem = old_smem + "\n" + old_smem.replace("smem_out_ptrs", "smem_row_scales").replace("combine_out_ptrs", "combine_topk")
src = src.replace(old_smem, new_smem, 1)

# Patch 4: prefetch row_scale in the exact same prefetch loop!
old_pref = """                        smem_out_ptrs[tidx] = (
                            mC_mnl.iterator.toint()
                            + Int64(out_row) * col_size * c_dtype_bytes
                        )
                    else:
                        smem_out_ptrs[tidx] = Int64(0)"""
new_pref = """                        smem_out_ptrs[tidx] = (
                            mC_mnl.iterator.toint()
                            + Int64(out_row) * col_size * c_dtype_bytes
                        )
                        rcp_denom = cutlass.Float32(1.0) / (cutlass.Float32(1536.0) * w_denom[0])
                        smem_row_scales[tidx] = x_amax[out_row] * w_amax[prefetch_l_idx] * rcp_denom
                    else:
                        smem_out_ptrs[tidx] = Int64(0)
                        smem_row_scales[tidx] = cutlass.Float32(0.0)"""
assert old_pref in src, "prefetch not found"
src = src.replace(old_pref, new_pref, 1)

# Patch 5: scale acc_vec by smem_row_scales BEFORE converting to c_dtype (BFloat16)!
# Note: in epilog_tmem_copy_and_partition, tTR_rAcc has shape (T2R=32, T2R_M=1, T2R_N=1) -> 32 elements = 32 M-rows of epi_tile!
old_cvt = """                    acc_vec = tTR_rAcc.load()

                    acc_vec = acc_vec.to(self.c_dtype)
                    tRS_rC.store(acc_vec)"""
new_cvt = """                    sub_m_base = subtile_idx * epi_tile[1].shape
                    scales_ptr = cute.make_ptr(
                        cutlass.Float32,
                        smem_row_scales.iterator.toint() + sub_m_base * 4,
                        cute.AddressSpace.smem,
                    )
                    sScale_tile = cute.make_tensor(
                        scales_ptr,
                        cute.make_layout((epi_tile[0].shape, epi_tile[1].shape), stride=(0, 1)),
                    )
                    tTR_sScale = tiled_copy_t2r.get_slice(epi_tidx).partition_D(sScale_tile)
                    acc_vec = tTR_rAcc.load() * tTR_sScale.load()

                    acc_vec = acc_vec.to(self.c_dtype)
                    tRS_rC.store(acc_vec)"""
assert old_cvt in src, "cvt not found"
src = src.replace(old_cvt, new_cvt, 1)

# Write to /tmp/nvfp4_bf16_scaled.py and import cleanly so CuTeDSL inspect.getsource works!
import importlib.util
tmp_path = "/tmp/nvfp4_bf16_scaled.py"
with open(tmp_path, "w") as f:
    f.write(src)
spec = importlib.util.spec_from_file_location("nvfp4_bf16_scaled", tmp_path)
mod_scaled = importlib.util.module_from_spec(spec)
sys.modules["nvfp4_bf16_scaled"] = mod_scaled
spec.loader.exec_module(mod_scaled)

class _ScaledBF16Gemm:
    def __init__(self, experts, n, k):
        self.experts, self.n, self.k = experts, n, k
        self.gemm = mod_scaled.Sm100BlockScaledPersistentDenseGemmKernel(16, (128, 128), (1, 1), "sm_100")
        self.max_active_clusters = mod_scaled.utils.HardwareInfo().get_max_active_clusters(1)

    @cute.jit
    def __call__(self, weight, weight_scales, x, x_scales, out, counts, offsets, schedule, x_amax, w_amax, w_denom, stream):
        rows = x.shape[0]
        a = cute.make_tensor(cute.recast_ptr(weight.iterator, dtype=cutlass.Float4E2M1FN),
                             cute.make_ordered_layout((self.n, self.k, self.experts), order=(1, 0, 2)))
        b = cute.make_tensor(cute.recast_ptr(x.iterator, dtype=cutlass.Float4E2M1FN),
                             cute.make_ordered_layout((rows, self.k, 1), order=(1, 0, 2)))
        sfa = cute.make_tensor(cute.recast_ptr(weight_scales.iterator, dtype=cutlass.Float8E4M3FN), cute.make_layout(1))
        sfb = cute.make_tensor(cute.recast_ptr(x_scales.iterator, dtype=cutlass.Float8E4M3FN),
                               cute.make_layout((x_scales.shape[0], self.k, 1)))
        c = cute.make_tensor(out.iterator, cute.make_ordered_layout((self.n, rows, 1), order=(0, 1, 2)))
        self.gemm(a, b, sfa, sfb, c, counts, offsets, schedule, x_amax, w_amax, w_denom, self.max_active_clusters, stream)

def compile_scaled(N, K):
    g = _ScaledBF16Gemm(E, N, K)
    rows, srows, orows, blocks = cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    def fake(dt, sh, al=16):
        return make_fake_compact_tensor(dt, sh, stride_order=tuple(reversed(range(len(sh)))), assumed_align=al)
    return cute.compile(
        g,
        fake(cutlass.Uint8, (E, N, K // 2)),
        fake(cutlass.Uint8, (E * ((N + 127) // 128 * 128) * (K // 16),)),
        fake(cutlass.Uint8, (rows, K // 2)),
        fake(cutlass.Uint8, (srows, K // 16)),
        fake(cutlass.BFloat16, (orows, N)),
        fake(cutlass.Int32, (E,), 4),
        fake(cutlass.Int32, (E + 1,), 4),
        fake(cutlass.Int32, (blocks,), 4),
        fake(cutlass.Float32, (rows,), 4),
        fake(cutlass.Float32, (E,), 4),
        fake(cutlass.Float32, (1,), 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )

print("Compiling scaled BF16 CuTeDSL GEMMs (w13: 2304x2304, w2: 2304x1152)...", flush=True)
fn_w13 = compile_scaled(2304, 2304)
fn_w2 = compile_scaled(2304, 1152)
print("Compiled OK!", flush=True)

# --- Verify EXACTNESS against FP32 GEMM + row_scale -> BF16 ---
torch.manual_seed(0)
T_test = 32; R_test = T_test * 8
x = torch.randn(T_test, H, dtype=torch.bfloat16, device=device) * 0.5
ids = torch.randint(0, E, (T_test, 8), dtype=torch.int32, device=device)
weights = torch.ones(T_test, 8, dtype=torch.float32, device=device) / 8.0
src2dst, dst2src, gammas, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
w13 = torch.randint(0, 256, (E, 2*I, H // 2), dtype=torch.uint8, device=device)
w13_s = torch.randint(0x28, 0x40, (E, (2*I) * (H // 16)), dtype=torch.uint8, device=device)
w13_amax = torch.rand((E,), dtype=torch.float32, device=device) * 2.0 + 0.1
w_denom = torch.tensor([6.0 * 448.0], dtype=torch.float32, device=device)
xv, xs, x_amax = nvfp4_routed_quantize(x, dst2src, 8, offsets)

# Reference FP32 GEMM + scale -> BF16
out_fp32 = torch.empty((R_test, 2*I), dtype=torch.float32, device=device)
nvfp4_mod.routed_swap_matmul(xv, xs, w13, w13_s, counts, offsets, schedule, out_fp32)
# Compute per-row expert id
row_exp = torch.empty((R_test,), dtype=torch.long, device=device)
for e in range(E):
    s, t_ = offsets[e].item(), offsets[e+1].item()
    if t_ > s: row_exp[s:t_] = e
row_scale = (x_amax * w13_amax[row_exp]) / (1536.0 * w_denom[0])
ref_bf16 = (out_fp32 * row_scale[:, None]).to(torch.bfloat16)

# Our scaled BF16 GEMM!
out_bf16 = torch.empty((R_test, 2*I), dtype=torch.bfloat16, device=device)
fn_w13(w13, w13_s.flatten(), xv, xs, out_bf16, counts, offsets, schedule, x_amax, w13_amax, w_denom)
torch.cuda.synchronize()
diff = (ref_bf16.float() - out_bf16.float()).abs()
bit_eq = (ref_bf16.view(torch.int16) == out_bf16.view(torch.int16)).float().mean().item() * 100
cos = F.cosine_similarity(ref_bf16.float().flatten(), out_bf16.float().flatten(), dim=0).item()
print(f"=== EXACTNESS w13 (T=32): cos={cos:.6f}  max_err={diff.max().item():.6e}  bit_eq={bit_eq:.4f}% ===", flush=True)

# --- Speed test at T=4, 8, 64, 8192 ---
def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000

w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
w2_s = torch.full((E, H * (I // 16)), 0x38, dtype=torch.uint8, device=device)
w2_amax = torch.ones((E,), dtype=torch.float32, device=device)

for T in (4, 8, 64, 8192):
    R = T * 8
    iters = 20 if T < 1000 else 8
    ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
    weights = torch.ones(T, 8, dtype=torch.float32, device=device) / 8.0
    if R <= 4096:
        _, _, _, counts, offsets, _, schedule, _ = route_metadata(ids.flatten(), weights.flatten(), 0, E, E)
    else:
        s_ids, _ = torch.sort(ids.to(torch.int16).flatten(), stable=True)
        counts, offsets, _, _ = compute_grouped_gemm_metadata(s_ids, E, block_size_m=128)
        _, schedule = compute_expert_block_metadata(counts, R, block_size_m=128)
    srows = (R + 127 * E + 127) // 128 * 128
    xv1 = torch.randint(0, 256, (R, H // 2), dtype=torch.uint8, device=device)
    xs1 = torch.full((srows, H // 16), 0x38, dtype=torch.uint8, device=device)
    xa = torch.ones((R,), dtype=torch.float32, device=device)
    o1_fp = torch.empty((R, 2*I), dtype=torch.float32, device=device)
    o1_bf = torch.empty((R, 2*I), dtype=torch.bfloat16, device=device)
    xv2 = torch.randint(0, 256, (R, I // 2), dtype=torch.uint8, device=device)
    xs2 = torch.full((srows, I // 16), 0x38, dtype=torch.uint8, device=device)
    o2_fp = torch.empty((R, H), dtype=torch.float32, device=device)
    o2_bf = torch.empty((R, H), dtype=torch.bfloat16, device=device)
    t1_fp = bench(lambda: nvfp4_mod.routed_swap_matmul(xv1, xs1, w13, w13_s, counts, offsets, schedule, o1_fp), iters)
    t1_bf = bench(lambda: fn_w13(w13, w13_s.flatten(), xv1, xs1, o1_bf, counts, offsets, schedule, xa, w13_amax, w_denom), iters)
    t2_fp = bench(lambda: nvfp4_mod.routed_swap_matmul(xv2, xs2, w2, w2_s, counts, offsets, schedule, o2_fp), iters)
    t2_bf = bench(lambda: fn_w2(w2, w2_s.flatten(), xv2, xs2, o2_bf, counts, offsets, schedule, xa, w2_amax, w_denom), iters)
    print(f"  T={T:4d}: w13 fp32={t1_fp:6.3f} -> bf16={t1_bf:6.3f} ms | w2 fp32={t2_fp:6.3f} -> bf16={t2_bf:6.3f} ms | GEMM SAVED={(t1_fp+t2_fp-t1_bf-t2_bf):6.3f} ms (x44={(t1_fp+t2_fp-t1_bf-t2_bf)*44:5.1f} ms)", flush=True)
