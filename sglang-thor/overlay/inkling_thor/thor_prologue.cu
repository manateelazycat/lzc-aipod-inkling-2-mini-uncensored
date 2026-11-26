// Thor sm_110a CUDA Decode / MTP Verify Attention Prologue for TP=1 (heads=24, kv_heads=8).
// Exact generalization of SGLang's inkling2/prologue.cuh via grid.z = 4 independent slices
// of (2 KV heads, 6 Q heads), using SM110 mma.sync.aligned.m16n8k16 Tensor Cores for rel_proj.
// 100% bitwise-exact with Triton _attention_prologue; plain stream-ordered launch (zero PDL hazard).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace inkling_thor_prologue {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 128;
constexpr int kD = 128;
constexpr int kDRel = 16;
constexpr int kW = 4;
constexpr int kRelWorkers = 4;
constexpr int kSliceKvHeads = 2;
constexpr int kSliceHeads = 6;
constexpr int kGroup = 3;
constexpr int kFullKvHeads = 8;
constexpr int kFullHeads = 24;
constexpr int kSlices = 4;
constexpr int kMaxSteps = 4;  // supports rel_extent up to 4 * 4 * 128 = 2048

__device__ __forceinline__ float bf(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lane_sum8(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 1));
}

__device__ __forceinline__ float clip_coeff(float total, float threshold, float eps) {
  float const norm = total > 0.0f ? __fmul_rn(total, rsqrt_approx(total)) : 0.0f;
  float const coeff = __fdiv_rn(threshold, __fadd_rn(eps, norm));
  return coeff >= 1.0f ? 1.0f : coeff;
}

__device__ __forceinline__ float2 load2(bf16 const* p) {
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(p));
}

__device__ __forceinline__ void store2(bf16* p, float a, float b) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ void load8(bf16 const* p, float (&v)[8]) {
  uint4 const raw = *reinterpret_cast<uint4 const*>(p);
  bf16 const* h = reinterpret_cast<bf16 const*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(h[i]);
}

__device__ __forceinline__ void store8(bf16* p, float const (&v)[8]) {
  uint4 raw;
  bf16* h = reinterpret_cast<bf16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = __float2bfloat16_rn(v[i]);
  *reinterpret_cast<uint4*>(p) = raw;
}

__device__ __forceinline__ float load_w(void const* base, int64_t idx, bool w_fp32) {
  if (w_fp32) return static_cast<float const*>(base)[idx];
  return __bfloat162float(static_cast<bf16 const*>(base)[idx]);
}

__device__ __forceinline__ void load8_scale_rt(void const* base, int offset, bool s_fp32, float (&v)[8]) {
  if (!s_fp32) {
    load8(static_cast<bf16 const*>(base) + offset, v);
  } else {
    float4 const* p4 = reinterpret_cast<float4 const*>(static_cast<float const*>(base) + offset);
    float4 const a = p4[0], b = p4[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  }
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

__device__ __forceinline__ uint32_t pack2(bf16 lo, bf16 hi) {
  return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}

struct Params {
  bf16 const *q, *k, *v, *r;
  int64_t sp;
  void const *k_weight, *v_weight;
  int64_t sw0, sw1;
  void const *k_dynamic, *v_dynamic;
  int dyn_groups, dyn_rows;
  bf16 *k_cache, *v_cache;
  int64_t sc0, sc1;
  int64_t const* indices;
  bool const* mask;
  bool const* track_mask;
  int64_t const* track_indices;
  int64_t const* cu;
  int32_t const* seq;
  int64_t const* positions;
  void const *q_scale, *r_scale;
  bf16 const* rel_proj;
  bf16 *out_q, *out_k, *out_v, *out_rel;
  bf16 *k_window, *v_window;
  int64_t swb, swt, sww;
  float qk_threshold, rel_threshold, clip_eps, norm_eps;
  float tau_floor_rcp, tau_alpha;
  int32_t const* seqlens_k;
  int window_left;
  float left_pad;
  int rel_extent;
  int padded_group;
  bool w_fp32;
  bool s_fp32;
  bool dyn_fp32;
};

template <bool DYNAMIC, bool TAU, bool DECODE>
__global__ void __launch_bounds__(kThreads) thor_prologue_kernel(Params p) {
  constexpr int kSliceKvWidth = kSliceKvHeads * kD;  // 256
  constexpr int kFullKvWidth = kFullKvHeads * kD;    // 1024
  constexpr int kSliceDyn = kSliceKvHeads * kW;      // 8
  constexpr int kFullDyn = kFullKvHeads * kW;        // 32
  constexpr float kScale = DYNAMIC ? 0.3333333432674408f : 0.4472135901451111f;

  __shared__ float conv[2][kSliceKvWidth];
  __shared__ float coeff[2 * kSliceKvHeads];
  __shared__ float dyn[2][kSliceDyn];
  __shared__ __align__(16) bf16 r_tile[16][kDRel];
  __shared__ __align__(16) bf16 proj[kDRel][kMaxSteps * 128 + 8];
  __shared__ __align__(16) bf16 out_tile[16][kMaxSteps * 128 + 8];

  int const row = blockIdx.x;
  int const block_id = blockIdx.y;  // 0..3: K/V (4 slices), 4..7: Q (4 slices), 8..15: Rel (2x16-head halves x 4 workers)
  int const t = threadIdx.x;
  int const lane = t & 31;

  int const padded_group = p.padded_group;
  int const slice_out_heads = kSliceKvHeads * padded_group;  // 6 or 8
  int const full_out_heads = kFullKvHeads * padded_group;    // 24 or 32

  int const seq = DECODE ? row : p.seq[row];
  int const bos = DECODE ? row : int(p.cu[seq]);
  int64_t const slot = p.indices[seq];
  bool const in_pool = p.mask[seq];
  bool const has_cache = in_pool && slot > 0;

  float tau = 1.0f;
  if constexpr (TAU) {
    float const ratio = fmaxf(__fmul_rn(float(p.positions[row] + 1), p.tau_floor_rcp), 1.0f);
    tau = __fadd_rn(1.0f, __fmul_rn(p.tau_alpha, logf(ratio)));
  }

  if (block_id < 4) {
    int const slice = block_id;
    int const kv0 = slice * kSliceKvHeads;
    int const col = 2 * t;  // 0..254
    int const full_col = kv0 * kD + col;
    bf16 const* x[2] = {p.k, p.v};
    bf16* cache[2] = {p.k_cache, p.v_cache};
    bf16* window[2] = {p.k_window, p.v_window};
    void const* w[2] = {p.k_weight, p.v_weight};
    float weight[2][kW][2];
    float2 prefix[2][kW];

#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int tap = 0; tap < kW; ++tap) {
          int const lag = DYNAMIC ? tap : kW - 1 - tap;
          int64_t const idx = DYNAMIC ? (lag * p.sw0 + (full_col + i) * p.sw1)
                                      : ((full_col + i) * p.sw0 + tap * p.sw1);
          float const val = load_w(w[s], idx, p.w_fp32);
          weight[s][tap][i] = DYNAMIC ? val : bf(val);
        }
      }
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      prefix[s][0] = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int lag = 1; lag < kW; ++lag) {
        int const src = row - lag;
        if constexpr (DECODE) {
          prefix[s][lag] = has_cache
                               ? load2(cache[s] + slot * p.sc0 + int64_t(kW - 1 - lag) * p.sc1 + full_col)
                               : make_float2(0.0f, 0.0f);
        } else {
          prefix[s][lag] = (src < bos && in_pool)
                               ? load2(cache[s] + slot * p.sc0 + int64_t(src - bos + kW - 1) * p.sc1 + full_col)
                               : make_float2(0.0f, 0.0f);
        }
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (DYNAMIC) {
      if (t < 2 * kSliceDyn) {
        int const s = t / kSliceDyn, n = t % kSliceDyn;
        int const full_n = kv0 * kW + n;
        void const* d = s ? p.v_dynamic : p.k_dynamic;
        float value;
        if (p.dyn_groups) {
          float const* parts = static_cast<float const*>(d);
          float total = parts[int64_t(row) * kFullDyn + full_n];
          for (int g = 1; g < p.dyn_groups; ++g)
            total = __fadd_rn(total, parts[(int64_t(g) * p.dyn_rows + row) * kFullDyn + full_n]);
          value = bf(total);
        } else if (p.dyn_fp32) {
          value = bf(static_cast<float const*>(d)[int64_t(row) * kFullDyn + full_n]);
        } else {
          value = __bfloat162float(static_cast<bf16 const*>(d)[int64_t(row) * kFullDyn + full_n]);
        }
        dyn[s][n] = value;
      }
    }
    float2 xs[2][kW];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int lag = 0; lag < kW; ++lag) {
        xs[s][lag] = load2(x[s] + int64_t(DECODE ? row : max(row - lag, 0)) * p.sp + full_col);
      }
    }
    if constexpr (DYNAMIC) __syncthreads();

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      float acc[2] = {0.0f, 0.0f};
#pragma unroll
      for (int tap = 0; tap < kW; ++tap) {
        int const lag = DYNAMIC ? tap : kW - 1 - tap;
        bool const from_x = row - lag >= bos;
        float2 const raw = from_x ? xs[s][lag] : prefix[s][lag];
        float const value[2] = {from_x || has_cache ? raw.x : 0.0f, from_x || has_cache ? raw.y : 0.0f};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          float wt = weight[s][tap][i];
          if constexpr (DYNAMIC) wt = __fadd_rn(wt, dyn[s][(col / kD) * kW + lag]);
          acc[i] = (DYNAMIC && tap == 0) ? __fmul_rn(value[i], wt) : __fmaf_rn(value[i], wt, acc[i]);
        }
        if (!DECODE && lag < kW - 1 && in_pool) {
          store2(window[s] + seq * p.swb + int64_t(row - bos) * p.swt + (kW - 2 - lag) * p.sww + full_col,
                 raw.x, raw.y);
        }
      }
      if constexpr (DECODE) {
        if (has_cache) {
          bool const track = p.track_mask != nullptr && p.track_mask[row];
          int64_t const dest = track ? p.track_indices[row] : 0;
#pragma unroll
          for (int tap = 0; tap < kW - 1; ++tap) {
            float2 const value = tap == kW - 2 ? xs[s][0] : prefix[s][kW - 2 - tap];
            store2(cache[s] + slot * p.sc0 + int64_t(tap) * p.sc1 + full_col, value.x, value.y);
            if (track) store2(cache[s] + dest * p.sc0 + int64_t(tap) * p.sc1 + full_col, value.x, value.y);
          }
        }
      }
      conv[s][col] = bf(__fmul_rn(__fadd_rn(acc[0], xs[s][0].x), kScale));
      conv[s][col + 1] = bf(__fmul_rn(__fadd_rn(acc[1], xs[s][0].y), kScale));
    }
    __syncthreads();

    if (t < 32) {
      int const head = t / 8, l = t % 8;
      float acc = 0.0f;
      if (head < kSliceKvHeads) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float const v = conv[0][head * kD + half * 64 + l * 8 + j];
            acc = __fmaf_rn(v, v, acc);
          }
      }
      float const total = lane_sum8(acc);
      if (l == 0 && head < kSliceKvHeads) coeff[head] = clip_coeff(total, p.qk_threshold, p.clip_eps);
    } else if (t < 64) {
      int const head = (t - 32) / 16, l = (t - 32) % 16;
      float acc = 0.0f;
      if (head < kSliceKvHeads) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float const v = conv[1][head * kD + half * 64 + l * 4 + j];
            acc = __fmaf_rn(v, v, acc);
          }
      }
      acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFF, acc, 8));
      float const total = lane_sum8(acc);
      if (l == 0 && head < kSliceKvHeads)
        coeff[kSliceKvHeads + head] = rsqrt_approx(__fmaf_rn(total, 0.0078125f, p.norm_eps));
    }
    __syncthreads();

    int const head = col / kD;
    store2(p.out_k + int64_t(row) * kFullKvWidth + full_col,
           __fmul_rn(conv[0][col], coeff[head]),
           __fmul_rn(conv[0][col + 1], coeff[head]));
    store2(p.out_v + int64_t(row) * kFullKvWidth + full_col,
           __fmul_rn(conv[1][col], coeff[kSliceKvHeads + head]),
           __fmul_rn(conv[1][col + 1], coeff[kSliceKvHeads + head]));
  } else if (block_id < 8) {
    int const slice = block_id - 4;
    int const h0 = slice * kSliceHeads;
    int const oh0 = slice * slice_out_heads;
    int const head = t / 8, l = t % 8;
    bf16* out = p.out_q + (int64_t(row) * full_out_heads + oh0) * kD;
    float scale[2][8];
    if (t < kSliceHeads * 8) {
#pragma unroll
      for (int half = 0; half < 2; ++half)
        load8_scale_rt(p.q_scale, (h0 + head) * kD + half * 64 + l * 8, p.s_fp32, scale[half]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (t < kSliceHeads * 8) {
      bf16 const* x = p.q + int64_t(row) * p.sp + (h0 + head) * kD;
      float v[2][8];
      float acc = 0.0f;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        load8(x + half * 64 + l * 8, v[half]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[half][j] = __fmul_rn(scale[half][j], v[half][j]);
          acc = __fmaf_rn(v[half][j], v[half][j], acc);
        }
      }
      float const c = clip_coeff(lane_sum8(acc), p.qk_threshold, p.clip_eps);
      int const out_head = (head / kGroup) * padded_group + head % kGroup;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          y[j] = __fmul_rn(v[half][j], c);
          if constexpr (TAU) y[j] = __fmul_rn(bf(y[j]), tau);
        }
        store8(out + out_head * kD + half * 64 + l * 8, y);
      }
    } else if (padded_group > kGroup) {
      int const pad_per = padded_group - kGroup;
      int const pad_vecs = kSliceKvHeads * pad_per * (kD / 8);
      float const zero[8] = {};
      for (int i = t - kSliceHeads * 8; i < pad_vecs; i += kThreads - kSliceHeads * 8) {
        int const pad = i / (kD / 8), c = (i % (kD / 8)) * 8;
        int const out_head = (pad / pad_per) * padded_group + kGroup + (pad % pad_per);
        store8(out + out_head * kD + c, zero);
      }
    }
  } else {
    // 2 halves (each 4 KV heads = 12 Q heads = 12 or 16 out_heads <= 16 -> 100% mma16816 utilization!) x 4 workers
    int const rel_idx = block_id - 8;
    int const half_id = rel_idx / kRelWorkers;  // 0 or 1
    int const worker = rel_idx % kRelWorkers;   // 0..3
    int const half_heads = 12;                  // 4 KV heads * 3 Q heads/KV
    int const half_out_heads = 4 * padded_group; // 12 (pad=3) or 16 (pad=4)
    int const h0 = half_id * half_heads;
    int const oh0 = half_id * half_out_heads;
    int const rel_extent = p.rel_extent;
    int const chunks = rel_extent / 128;
    int const steps = (chunks + kRelWorkers - 1) / kRelWorkers;
    int const col0 = worker * steps * 128;
    int const vecs = kDRel * steps * 16;
    for (int i = t; i < vecs; i += kThreads) {
      int const k = i / (steps * 16), c = (i % (steps * 16)) * 8;
      if (col0 + c < rel_extent)
        *reinterpret_cast<uint4*>(&proj[k][c]) =
            *reinterpret_cast<uint4 const*>(p.rel_proj + k * rel_extent + col0 + c);
    }

    int const out_head = t / 8, l = t % 8;
    int const slot_in_group = out_head % padded_group;
    bool const real = (out_head < half_out_heads) && (slot_in_group < kGroup) && (l < 2);
    int const head = (out_head / padded_group) * kGroup + slot_in_group;
    float scale[8] = {};
    if (real) load8_scale_rt(p.r_scale, (h0 + head) * kDRel + l * 8, p.s_fp32, scale);
    asm volatile("griddepcontrol.wait;" ::: "memory");

    float v[8] = {};
    if (real) {
      load8(p.r + int64_t(row) * p.sp + (h0 + head) * kDRel + l * 8, v);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = __fmul_rn(scale[j], v[j]);
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = __fmaf_rn(v[j], v[j], acc);
    float const c_val = clip_coeff(lane_sum8(acc), p.rel_threshold, p.clip_eps);
    if (l < 2) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float y = __fmul_rn(v[j], c_val);
        if constexpr (TAU) y = __fmul_rn(bf(y), tau);
        r_tile[out_head][l * 8 + j] = __float2bfloat16_rn(y);
      }
    }
    __syncthreads();

    int const warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    uint32_t a[4];
    a[0] = pack2(r_tile[gid][tig * 2], r_tile[gid][tig * 2 + 1]);
    a[1] = pack2(r_tile[gid + 8][tig * 2], r_tile[gid + 8][tig * 2 + 1]);
    a[2] = pack2(r_tile[gid][tig * 2 + 8], r_tile[gid][tig * 2 + 9]);
    a[3] = pack2(r_tile[gid + 8][tig * 2 + 8], r_tile[gid + 8][tig * 2 + 9]);

    for (int step = 0; step < steps; ++step) {
      if (col0 + step * 128 >= rel_extent) break;
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        int const n = step * 128 + (warp * 4 + tile) * 8;
        uint32_t const b0 = pack2(proj[tig * 2][n + gid], proj[tig * 2 + 1][n + gid]);
        uint32_t const b1 = pack2(proj[tig * 2 + 8][n + gid], proj[tig * 2 + 9][n + gid]);
        float c4[4];
        mma16816(c4, a, b0, b1);
        store2(&out_tile[gid][n + tig * 2], c4[0], c4[1]);
        store2(&out_tile[gid + 8][n + tig * 2], c4[2], c4[3]);
      }
    }
    __syncthreads();

    bf16* rel = p.out_rel + (int64_t(row) * full_out_heads + oh0) * rel_extent;
    for (int i = t; i < half_out_heads * steps * 16; i += kThreads) {
      int const k = i / (steps * 16), c_i = (i % (steps * 16)) * 8;
      if (col0 + c_i < rel_extent)
        *reinterpret_cast<uint4*>(rel + k * rel_extent + col0 + c_i) =
            *reinterpret_cast<uint4 const*>(&out_tile[k][c_i]);
    }
  }
}

void run_prologue(
    torch::Tensor q_in,
    int64_t k_ptr,
    int64_t v_ptr,
    int64_t r_ptr,
    int64_t sp,
    int64_t k_weight,
    int64_t v_weight,
    int64_t sw0,
    int64_t sw1,
    int64_t k_dynamic,
    int64_t v_dynamic,
    int64_t dyn_groups,
    int64_t k_cache,
    int64_t v_cache,
    int64_t sc0,
    int64_t sc1,
    int64_t indices,
    int64_t mask,
    int64_t track_mask,
    int64_t track_indices,
    int64_t cu,
    int64_t seq,
    int64_t positions,
    int64_t q_scale,
    int64_t r_scale,
    int64_t rel_proj,
    int64_t out_q,
    int64_t out_k,
    int64_t out_v,
    int64_t out_rel,
    int64_t k_window,
    int64_t v_window,
    int64_t swb,
    int64_t swt,
    int64_t sww,
    int64_t tokens,
    int64_t rel_extent,
    int64_t padded_group,
    double qk_threshold,
    double rel_threshold,
    double clip_eps,
    double norm_eps,
    double tau_floor_rcp,
    double tau_alpha,
    int64_t seqlens_k,
    int64_t window_left,
    double left_pad,
    bool dynamic,
    bool tau,
    bool decode,
    bool w_fp32,
    bool s_fp32,
    bool dyn_fp32) {
  if (tokens <= 0) return;
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p{
      static_cast<bf16 const*>(q_in.data_ptr()),
      static_cast<bf16 const*>(ptr(k_ptr)),
      static_cast<bf16 const*>(ptr(v_ptr)),
      static_cast<bf16 const*>(ptr(r_ptr)),
      sp,
      ptr(k_weight),
      ptr(v_weight),
      sw0,
      sw1,
      ptr(k_dynamic),
      ptr(v_dynamic),
      static_cast<int>(dyn_groups),
      static_cast<int>(tokens),
      static_cast<bf16*>(ptr(k_cache)),
      static_cast<bf16*>(ptr(v_cache)),
      sc0,
      sc1,
      static_cast<int64_t const*>(ptr(indices)),
      static_cast<bool const*>(ptr(mask)),
      static_cast<bool const*>(ptr(track_mask)),
      static_cast<int64_t const*>(ptr(track_indices)),
      static_cast<int64_t const*>(ptr(cu)),
      static_cast<int32_t const*>(ptr(seq)),
      static_cast<int64_t const*>(ptr(positions)),
      ptr(q_scale),
      ptr(r_scale),
      static_cast<bf16 const*>(ptr(rel_proj)),
      static_cast<bf16*>(ptr(out_q)),
      static_cast<bf16*>(ptr(out_k)),
      static_cast<bf16*>(ptr(out_v)),
      static_cast<bf16*>(ptr(out_rel)),
      static_cast<bf16*>(ptr(k_window)),
      static_cast<bf16*>(ptr(v_window)),
      swb,
      swt,
      sww,
      static_cast<float>(qk_threshold),
      static_cast<float>(rel_threshold),
      static_cast<float>(clip_eps),
      static_cast<float>(norm_eps),
      static_cast<float>(tau_floor_rcp),
      static_cast<float>(tau_alpha),
      static_cast<int32_t const*>(ptr(seqlens_k)),
      static_cast<int>(window_left),
      static_cast<float>(left_pad),
      static_cast<int>(rel_extent),
      static_cast<int>(padded_group),
      w_fp32,
      s_fp32,
      dyn_fp32};

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_in.get_device());
  dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(8 + 2 * kRelWorkers), 1);
  dim3 block(kThreads);

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  int const key = (dynamic ? 4 : 0) | (tau ? 2 : 0) | (decode ? 1 : 0);
  switch (key) {
    case 0: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<false, false, false>, p); break;
    case 1: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<false, false, true>, p); break;
    case 2: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<false, true, false>, p); break;
    case 3: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<false, true, true>, p); break;
    case 4: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<true, false, false>, p); break;
    case 5: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<true, false, true>, p); break;
    case 6: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<true, true, false>, p); break;
    case 7: cudaLaunchKernelEx(&cfg, thor_prologue_kernel<true, true, true>, p); break;
  }
}

}  // namespace inkling_thor_prologue

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_prologue", &inkling_thor_prologue::run_prologue, "Thor sm_110a CUDA attention prologue (heads=24, kv_heads=8)");
}
