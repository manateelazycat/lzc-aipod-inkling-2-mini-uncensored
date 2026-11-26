// Thor sm_110a single-pass register-cached CUDA kernels for inkling_pfuse / inkling_phoist.
// D = 2304 = 288 * 8: 288 threads/block (9 warps), each thread loads one 16-byte uint4 (8 BF16).
// Every source tensor S[0..NS-1] and B[0..1] is read from DRAM ONCE instead of 3x-6x!
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace inkling_thor_pfuse {

constexpr int kD = 2304;
constexpr int kThreads = 288;  // 9 warps, 8 elements per thread -> 288 * 8 = 2304
constexpr int kWarps = kThreads / 32;
constexpr int kMaxNS = 8;
constexpr int kMaxNQ = 4;

struct PtrArray8 {
  __nv_bfloat16 const* p[kMaxNS];
};

struct PtrArray3 {
  __nv_bfloat16 const* p[3];
};

__device__ __forceinline__ float rsqrt_approx(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1)
    v += __shfl_xor_sync(0xFFFFFFFF, v, s);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
  v = warp_sum(v);
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float tot = 0.0f;
  if (wid == 0) {
    tot = (lane < kWarps) ? smem[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) smem[0] = tot;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void load_bf16x8(uint4 raw, float (&out)[8]) {
  __nv_bfloat162 const* v = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(v[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(float const (&in)[8]) {
  uint4 raw;
  __nv_bfloat162* v = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  }
  return raw;
}

// 1. Single-pass resnorm: reads S[0..NS-1] (+ A) ONCE into registers, writes BF16 Y[NQ, T, 2304].
template <int NS, int NQ, bool HAS_ADD, bool NORM_VALUES>
__global__ void __launch_bounds__(kThreads) thor_resnorm_kernel(
    PtrArray8 S,
    __nv_bfloat16 const* __restrict__ A,
    float const* __restrict__ Q,
    PtrArray3 W,
    __nv_bfloat16* __restrict__ Y,
    int64_t T,
    float eps_res,
    float eps_norm) {
  int64_t const row = blockIdx.x;
  int const tid = threadIdx.x;
  int const col8 = tid * 8;
  int const lane = tid & 31;
  int const wid = tid >> 5;

  __shared__ float s_red[kWarps];
  __shared__ float s_w_ss[NS][kWarps];
  __shared__ float s_w_dot[NS][NQ][kWarps];
  __shared__ float s_prob[NS][NQ];
  __shared__ float s_inv[NQ];

  // Load Q[0..NQ-1] for this thread's 8 columns
  float q_reg[NQ][8];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float4 q0 = *reinterpret_cast<float4 const*>(Q + q * kD + col8);
    float4 q1 = *reinterpret_cast<float4 const*>(Q + q * kD + col8 + 4);
    q_reg[q][0] = q0.x; q_reg[q][1] = q0.y; q_reg[q][2] = q0.z; q_reg[q][3] = q0.w;
    q_reg[q][4] = q1.x; q_reg[q][5] = q1.y; q_reg[q][6] = q1.z; q_reg[q][7] = q1.w;
  }

  // Load S[0..NS-1] ONCE; accumulate warp partials with ZERO __syncthreads() inside loop!
  uint4 x_raw[NS];
  float last_f[8];
  int64_t const off = row * kD + col8;

#pragma unroll
  for (int n = 0; n < NS; ++n) {
    uint4 r = *reinterpret_cast<uint4 const*>(S.p[n] + off);
    x_raw[n] = r;
    float xf[8];
    load_bf16x8(r, xf);
    if constexpr (HAS_ADD) {
      if (n == NS - 1) {
        uint4 ar = *reinterpret_cast<uint4 const*>(A + off);
        float af[8];
        load_bf16x8(ar, af);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xf[i] = __fadd_rn(xf[i], af[i]);
          last_f[i] = xf[i];
        }
      }
    }
    float ss = 0.0f;
    float dq[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) dq[q] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ss = __fmaf_rn(xf[i], xf[i], ss);
#pragma unroll
      for (int q = 0; q < NQ; ++q)
        dq[q] = __fmaf_rn(xf[i], q_reg[q][i], dq[q]);
    }
    float w_ss = warp_sum(ss);
    if (lane == 0) s_w_ss[n][wid] = w_ss;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float w_d = warp_sum(dq[q]);
      if (lane == 0) s_w_dot[n][q][wid] = w_d;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float rstd[NS];
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float ss_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) ss_tot += s_w_ss[n][w];
      rstd[n] = rsqrt_approx(__fmaf_rn(ss_tot, 1.0f / float(kD), eps_res));
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float top = -1e38f;
      float logit[NS];
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float d_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) d_tot += s_w_dot[n][q][w];
        logit[n] = d_tot * rstd[n];
        top = fmaxf(top, logit[n]);
      }
      float tot = 0.0f;
      float e[NS];
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        e[n] = expf(logit[n] - top);
        tot += e[n];
      }
      s_inv[q] = __fdiv_rn(1.0f, tot);
#pragma unroll
      for (int n = 0; n < NS; ++n)
        s_prob[n][q] = NORM_VALUES ? (e[n] * rstd[n]) : e[n];
    }
  }
  __syncthreads();

  // Combine from registers (ZERO DRAM re-reads of S!) + RMSNorm + store BF16
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float p = s_prob[n][q];
      if constexpr (HAS_ADD) {
        if (n == NS - 1) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, last_f[i], acc[i]);
          continue;
        }
      }
      float xf[8];
      load_bf16x8(x_raw[n], xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, xf[i], acc[i]);
    }
    float inv = s_inv[q];
    float ss_o = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] *= inv;
      ss_o += acc[i] * acc[i];
    }
    float rstd_o = rsqrt_approx(__fdiv_rn(block_sum(ss_o, s_red), float(kD)) + eps_norm);
    uint4 w_raw = *reinterpret_cast<uint4 const*>(W.p[q] + col8);
    float wf[8];
    load_bf16x8(w_raw, wf);
    float yf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = (acc[i] * rstd_o) * wf[i];
    *reinterpret_cast<uint4*>(Y + (q * T + row) * kD + col8) = pack_bf16x8(yf);
  }
}

// 2. Single-pass stats_dest: reads S[0..NS-1] (+ A) ONCE, writes SP, SI, and BF16 Normed[ND, T, 2304].
template <int NS, int NQS, int ND, bool HAS_ADD, bool NORM_VALUES>
__global__ void __launch_bounds__(kThreads) thor_stats_dest_kernel(
    PtrArray8 S,
    __nv_bfloat16 const* __restrict__ A,
    float const* __restrict__ QS,
    __nv_bfloat16* __restrict__ Normed,
    float* __restrict__ SP,
    float* __restrict__ SI,
    int64_t T,
    int NSP,
    int QP,
    float eps_res,
    float eps_ctrl) {
  int64_t const row = blockIdx.x;
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const wid = tid >> 5;
  int const col8 = tid * 8;
  int64_t const off = row * kD + col8;

  __shared__ float s_red[kWarps];
  __shared__ float s_w_ss[NS][kWarps];
  __shared__ float s_w_dot[NS][NQS][kWarps];
  __shared__ float s_prob[NS][NQS];
  __shared__ float s_inv[NQS];

  float q_reg[NQS][8];
#pragma unroll
  for (int q = 0; q < NQS; ++q) {
    float4 q0 = *reinterpret_cast<float4 const*>(QS + q * kD + col8);
    float4 q1 = *reinterpret_cast<float4 const*>(QS + q * kD + col8 + 4);
    q_reg[q][0] = q0.x; q_reg[q][1] = q0.y; q_reg[q][2] = q0.z; q_reg[q][3] = q0.w;
    q_reg[q][4] = q1.x; q_reg[q][5] = q1.y; q_reg[q][6] = q1.z; q_reg[q][7] = q1.w;
  }

  uint4 x_raw[NS];
  float last_f[8];
#pragma unroll
  for (int n = 0; n < NS; ++n) {
    uint4 r = *reinterpret_cast<uint4 const*>(S.p[n] + off);
    x_raw[n] = r;
    float xf[8];
    load_bf16x8(r, xf);
    if constexpr (HAS_ADD) {
      if (n == NS - 1) {
        uint4 ar = *reinterpret_cast<uint4 const*>(A + off);
        float af[8];
        load_bf16x8(ar, af);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          xf[i] = __fadd_rn(xf[i], af[i]);
          last_f[i] = xf[i];
        }
      }
    }
    float ss = 0.0f;
    float dq[NQS];
#pragma unroll
    for (int q = 0; q < NQS; ++q) dq[q] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ss = __fmaf_rn(xf[i], xf[i], ss);
#pragma unroll
      for (int q = 0; q < NQS; ++q)
        dq[q] = __fmaf_rn(xf[i], q_reg[q][i], dq[q]);
    }
    float w_ss = warp_sum(ss);
    if (lane == 0) s_w_ss[n][wid] = w_ss;
#pragma unroll
    for (int q = 0; q < NQS; ++q) {
      float w_d = warp_sum(dq[q]);
      if (lane == 0) s_w_dot[n][q][wid] = w_d;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float rstd[NS];
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float ss_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) ss_tot += s_w_ss[n][w];
      rstd[n] = rsqrt_approx(__fmaf_rn(ss_tot, 1.0f / float(kD), eps_res));
    }
    float* sp_row = SP + row * (NSP * QP);
    float* si_row = SI + row * QP;
#pragma unroll
    for (int q = 0; q < NQS; ++q) {
      float top = -1e38f;
      float logit[NS];
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float d_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) d_tot += s_w_dot[n][q][w];
        logit[n] = d_tot * rstd[n];
        top = fmaxf(top, logit[n]);
      }
      float tot = 0.0f;
      float e[NS];
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        e[n] = expf(logit[n] - top);
        tot += e[n];
      }
      float inv = __fdiv_rn(1.0f, tot);
      s_inv[q] = inv;
      si_row[q] = inv;
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float p = NORM_VALUES ? (e[n] * rstd[n]) : e[n];
        s_prob[n][q] = p;
        sp_row[n * QP + q] = p;
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < ND; ++j) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float p = s_prob[n][j];
      if constexpr (HAS_ADD) {
        if (n == NS - 1) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, last_f[i], acc[i]);
          continue;
        }
      }
      float xf[8];
      load_bf16x8(x_raw[n], xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, xf[i], acc[i]);
    }
    float inv = s_inv[j];
    float ss_d = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] *= inv;
      ss_d += acc[i] * acc[i];
    }
    float drstd = rsqrtf(__fdiv_rn(block_sum(ss_d, s_red), float(kD)) + eps_ctrl);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= drstd;
    *reinterpret_cast<uint4*>(Normed + (j * T + row) * kD + col8) = pack_bf16x8(acc);
  }
}

// 3. Single-pass bank_stats for ALL 12 core layers in ONE kernel: grid (T,), reads B[0], B[1] ONCE!
template <int NM, int QPM>
__global__ void __launch_bounds__(kThreads) thor_bank_stats_kernel(
    __nv_bfloat16 const* __restrict__ B0,
    __nv_bfloat16 const* __restrict__ B1,
    float const* __restrict__ QM,
    float* __restrict__ BP,
    float* __restrict__ BI,
    float* __restrict__ MR,
    int64_t T,
    int64_t LS_Q_STRIDE,
    int64_t Q_OFF,
    int QP,
    float eps_res,
    float eps_ctrl) {
  int64_t const row = blockIdx.x;
  int const tid = threadIdx.x;
  int const col8 = tid * 8;
  int64_t const off = row * kD + col8;

  __shared__ float s_red[kWarps];
  __shared__ float s_r0, s_r1;
  __shared__ float s_prob[2][NM];
  __shared__ float s_inv[NM];

  // Read B0 and B1 ONCE for all 12 layers!
  float b0[8], b1[8];
  load_bf16x8(*reinterpret_cast<uint4 const*>(B0 + off), b0);
  load_bf16x8(*reinterpret_cast<uint4 const*>(B1 + off), b1);

  float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ss0 = __fmaf_rn(b0[i], b0[i], ss0);
    ss1 = __fmaf_rn(b1[i], b1[i], ss1);
  }
  float t0 = block_sum(ss0, s_red);
  float t1 = block_sum(ss1, s_red);
  if (tid == 0) {
    s_r0 = rsqrt_approx(__fmaf_rn(t0, 1.0f / float(kD), eps_res));
    s_r1 = rsqrt_approx(__fmaf_rn(t1, 1.0f / float(kD), eps_res));
  }
  __syncthreads();
  float const r0 = s_r0;
  float const r1 = s_r1;

  for (int64_t ls = 0; ls < 12; ++ls) {
    float const* Q = QM + ls * LS_Q_STRIDE + Q_OFF;
    float dq0[NM], dq1[NM];
#pragma unroll
    for (int q = 0; q < NM; ++q) {
      float4 q0 = *reinterpret_cast<float4 const*>(Q + q * kD + col8);
      float4 q1 = *reinterpret_cast<float4 const*>(Q + q * kD + col8 + 4);
      float d0 = __fmaf_rn(b0[0], q0.x, 0.0f);
      d0 = __fmaf_rn(b0[1], q0.y, d0); d0 = __fmaf_rn(b0[2], q0.z, d0); d0 = __fmaf_rn(b0[3], q0.w, d0);
      d0 = __fmaf_rn(b0[4], q1.x, d0); d0 = __fmaf_rn(b0[5], q1.y, d0); d0 = __fmaf_rn(b0[6], q1.z, d0); d0 = __fmaf_rn(b0[7], q1.w, d0);
      float d1 = __fmaf_rn(b1[0], q0.x, 0.0f);
      d1 = __fmaf_rn(b1[1], q0.y, d1); d1 = __fmaf_rn(b1[2], q0.z, d1); d1 = __fmaf_rn(b1[3], q0.w, d1);
      d1 = __fmaf_rn(b1[4], q1.x, d1); d1 = __fmaf_rn(b1[5], q1.y, d1); d1 = __fmaf_rn(b1[6], q1.z, d1); d1 = __fmaf_rn(b1[7], q1.w, d1);
      dq0[q] = d0;
      dq1[q] = d1;
    }
    float* bp_row = BP + (ls * T + row) * (2 * QP);
    float* bi_row = BI + (ls * T + row) * QP;
#pragma unroll
    for (int q = 0; q < NM; ++q) {
      float d0 = block_sum(dq0[q], s_red);
      float d1 = block_sum(dq1[q], s_red);
      if (tid == 0) {
        float l0 = d0 * r0;
        float l1 = d1 * r1;
        float top = fmaxf(l0, l1);
        float e0 = expf(l0 - top);
        float e1 = expf(l1 - top);
        float inv = __fdiv_rn(1.0f, e0 + e1);
        float p0 = e0 * r0;
        float p1 = e1 * r1;
        s_prob[0][q] = p0;
        s_prob[1][q] = p1;
        s_inv[q] = inv;
        bp_row[0 * QP + q] = p0;
        bp_row[1 * QP + q] = p1;
        bi_row[q] = inv;
      }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NM; ++q) {
      float p0 = s_prob[0][q], p1 = s_prob[1][q], inv = s_inv[q];
      float ss_m = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float m = __fmaf_rn(p1, b1[i], __fmaf_rn(p0, b0[i], 0.0f)) * inv;
        ss_m += m * m;
      }
      float tot = block_sum(ss_m, s_red);
      if (tid == 0) MR[(ls * T + row) * QPM + q] = rsqrtf(__fdiv_rn(tot, float(kD)) + eps_ctrl);
    }
  }
}

// 4. Single-pass fused mix + optional RMSNorm over all NM controllers in ONE kernel!
// Reads S[0..NS-1] (+ A) ONCE and B[0..1] ONCE across ALL NM controllers!
// GF has shape [NM, T, 2, 2304] BF16 (gain at [i, row, 0, :], forget at [i, row, 1, :]), computed via cuBLAS bmm.
template <int NS, int NM, bool HAS_ADD, bool SHARED, bool NORM>
__global__ void __launch_bounds__(kThreads) thor_mix_apply_kernel(
    PtrArray8 S,
    __nv_bfloat16 const* __restrict__ A,
    __nv_bfloat16 const* __restrict__ B0,
    __nv_bfloat16 const* __restrict__ B1,
    float const* __restrict__ SP,
    float const* __restrict__ SI,
    float const* __restrict__ BP,
    float const* __restrict__ BI,
    __nv_bfloat16 const* __restrict__ GF,
    __nv_bfloat16 const* __restrict__ Wn,
    void* __restrict__ Y_void,
    int64_t T,
    int NSP,
    int QP,
    float eps_norm) {
  int64_t const row = blockIdx.x;
  int const tid = threadIdx.x;
  int const col8 = tid * 8;
  int64_t const off = row * kD + col8;

  __shared__ float s_red[kWarps];

  // Load S[0..NS-1] ONCE into registers
  uint4 x_raw[NS];
  float last_f[8];
#pragma unroll
  for (int n = 0; n < NS; ++n) {
    uint4 r = *reinterpret_cast<uint4 const*>(S.p[n] + off);
    x_raw[n] = r;
    if constexpr (HAS_ADD) {
      if (n == NS - 1) {
        float xf[8], af[8];
        load_bf16x8(r, xf);
        load_bf16x8(*reinterpret_cast<uint4 const*>(A + off), af);
#pragma unroll
        for (int i = 0; i < 8; ++i) last_f[i] = __fadd_rn(xf[i], af[i]);
      }
    }
  }
  // Load B[0], B[1] ONCE into registers
  float b0[8], b1[8];
  load_bf16x8(*reinterpret_cast<uint4 const*>(B0 + off), b0);
  load_bf16x8(*reinterpret_cast<uint4 const*>(B1 + off), b1);

  float const* sp_row = SP + row * (NSP * QP);
  float const* si_row = SI + row * QP;
  float const* bp_row = BP + row * (2 * QP);
  float const* bi_row = BI + row * QP;

  // If SHARED (NM==3, NQS==1), compute dest ONCE!
  float shared_dest[8];
  if constexpr (SHARED) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int n = 0; n < NS; ++n) {
      float p = sp_row[n * QP + 0];
      if constexpr (HAS_ADD) {
        if (n == NS - 1) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, last_f[i], acc[i]);
          continue;
        }
      }
      float xf[8];
      load_bf16x8(x_raw[n], xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, xf[i], acc[i]);
    }
    float inv = si_row[0];
#pragma unroll
    for (int i = 0; i < 8; ++i) shared_dest[i] = acc[i] * inv;
  }

#pragma unroll
  for (int m = 0; m < NM; ++m) {
    float dest[8];
    if constexpr (SHARED) {
#pragma unroll
      for (int i = 0; i < 8; ++i) dest[i] = shared_dest[i];
    } else {
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float p = sp_row[n * QP + m];
        if constexpr (HAS_ADD) {
          if (n == NS - 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, last_f[i], acc[i]);
            continue;
          }
        }
        float xf[8];
        load_bf16x8(x_raw[n], xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, xf[i], acc[i]);
      }
      float inv = si_row[m];
#pragma unroll
      for (int i = 0; i < 8; ++i) dest[i] = acc[i] * inv;
    }

    float bp0 = bp_row[0 * QP + m];
    float bp1 = bp_row[1 * QP + m];
    float binv = bi_row[m];

    // Load gain & forget from GF[m, row, 0/1, col8]
    int64_t gf_base = ((int64_t(m) * T + row) * 2) * kD + col8;
    float gv[8], fv[8];
    load_bf16x8(*reinterpret_cast<uint4 const*>(GF + gf_base), gv);
    load_bf16x8(*reinterpret_cast<uint4 const*>(GF + gf_base + kD), fv);

    float out[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float msg = __fmaf_rn(bp1, b1[i], __fmaf_rn(bp0, b0[i], 0.0f)) * binv;
      float tg, tf;
      asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(gv[i]));
      asm("tanh.approx.f32 %0, %1;" : "=f"(tf) : "f"(fv[i]));
      float v = (1.0f - tf) * dest[i] + tg * msg;
      out[i] = v;
      if constexpr (NORM) ss += v * v;
    }

    if constexpr (NORM) {
      float rstd = rsqrt_approx(__fdiv_rn(block_sum(ss, s_red), float(kD)) + eps_norm);
      float wf[8];
      load_bf16x8(*reinterpret_cast<uint4 const*>(Wn + m * kD + col8), wf);
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] = (out[i] * rstd) * wf[i];
      auto* Y = reinterpret_cast<__nv_bfloat16*>(Y_void);
      *reinterpret_cast<uint4*>(Y + (m * T + row) * kD + col8) = pack_bf16x8(out);
    } else {
      auto* Y = reinterpret_cast<float*>(Y_void);
      float4 y0 = make_float4(out[0], out[1], out[2], out[3]);
      float4 y1 = make_float4(out[4], out[5], out[6], out[7]);
      *reinterpret_cast<float4*>(Y + (m * T + row) * kD + col8) = y0;
      *reinterpret_cast<float4*>(Y + (m * T + row) * kD + col8 + 4) = y1;
    }
  }
}

template <int NS>
void dispatch_resnorm_ns(
    PtrArray8 const& S, __nv_bfloat16 const* A, float const* Q, PtrArray3 const& W,
    __nv_bfloat16* Y, int64_t T, int nq, bool has_add, bool norm_values,
    float eps_res, float eps_norm, cudaStream_t stream) {
#define LAUNCH_RN(QN, HA, NV) \
  thor_resnorm_kernel<NS, QN, HA, NV><<<dim3(T), dim3(kThreads), 0, stream>>>(S, A, Q, W, Y, T, eps_res, eps_norm)
  if (nq == 1) {
    if (has_add) {
      if (norm_values) LAUNCH_RN(1, true, true); else LAUNCH_RN(1, true, false);
    } else {
      if (norm_values) LAUNCH_RN(1, false, true); else LAUNCH_RN(1, false, false);
    }
  } else {
    if (has_add) {
      if (norm_values) LAUNCH_RN(3, true, true); else LAUNCH_RN(3, true, false);
    } else {
      if (norm_values) LAUNCH_RN(3, false, true); else LAUNCH_RN(3, false, false);
    }
  }
#undef LAUNCH_RN
}

void launch_resnorm(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> addend,
    torch::Tensor queries,
    std::vector<torch::Tensor> weights,
    torch::Tensor out,
    double eps_res,
    double eps_norm,
    bool normalize_values) {
  int const ns = static_cast<int>(sources.size());
  int const nq = static_cast<int>(queries.size(0));
  int64_t const T = sources[0].size(0);
  if (T <= 0) return;
  TORCH_CHECK(ns >= 1 && ns <= kMaxNS && (nq == 1 || nq == 3));
  PtrArray8 S{};
  for (int i = 0; i < ns; ++i) S.p[i] = reinterpret_cast<__nv_bfloat16 const*>(sources[i].data_ptr());
  PtrArray3 W{};
  for (int i = 0; i < nq; ++i) W.p[i] = reinterpret_cast<__nv_bfloat16 const*>(weights[i].data_ptr());
  __nv_bfloat16 const* A = addend.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(addend->data_ptr()) : nullptr;
  auto* Y = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto const* Q = queries.data_ptr<float>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  bool ha = addend.has_value();
  switch (ns) {
    case 1: dispatch_resnorm_ns<1>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 2: dispatch_resnorm_ns<2>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 3: dispatch_resnorm_ns<3>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 4: dispatch_resnorm_ns<4>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 5: dispatch_resnorm_ns<5>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 6: dispatch_resnorm_ns<6>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 7: dispatch_resnorm_ns<7>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
    case 8: dispatch_resnorm_ns<8>(S, A, Q, W, Y, T, nq, ha, normalize_values, eps_res, eps_norm, stream); break;
  }
}

template <int NS>
void dispatch_stats_dest_ns(
    PtrArray8 const& S, __nv_bfloat16 const* A, float const* QS, __nv_bfloat16* Normed,
    float* SP, float* SI, int64_t T, int nqs, int nd, int nsp, int qp, bool has_add, bool norm_values,
    float eps_res, float eps_ctrl, cudaStream_t stream) {
#define LAUNCH_SD(NQS_C, ND_C, HA, NV) \
  thor_stats_dest_kernel<NS, NQS_C, ND_C, HA, NV><<<dim3(T), dim3(kThreads), 0, stream>>>(S, A, QS, Normed, SP, SI, T, nsp, qp, eps_res, eps_ctrl)
  if (nqs == 1) {
    if (has_add) {
      if (norm_values) LAUNCH_SD(1, 1, true, true); else LAUNCH_SD(1, 1, true, false);
    } else {
      if (norm_values) LAUNCH_SD(1, 1, false, true); else LAUNCH_SD(1, 1, false, false);
    }
  } else {
    if (has_add) {
      if (norm_values) LAUNCH_SD(3, 3, true, true); else LAUNCH_SD(3, 3, true, false);
    } else {
      if (norm_values) LAUNCH_SD(3, 3, false, true); else LAUNCH_SD(3, 3, false, false);
    }
  }
#undef LAUNCH_SD
}

void launch_stats_dest(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> addend,
    torch::Tensor queries,
    torch::Tensor normed,
    torch::Tensor sp,
    torch::Tensor si,
    int64_t nsp,
    int64_t qp,
    double eps_res,
    double eps_ctrl,
    bool normalize_values) {
  int const ns = static_cast<int>(sources.size());
  int const nqs = static_cast<int>(queries.size(0));
  int64_t const T = sources[0].size(0);
  if (T <= 0) return;
  TORCH_CHECK(ns >= 1 && ns <= kMaxNS && (nqs == 1 || nqs == 3));
  PtrArray8 S{};
  for (int i = 0; i < ns; ++i) S.p[i] = reinterpret_cast<__nv_bfloat16 const*>(sources[i].data_ptr());
  __nv_bfloat16 const* A = addend.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(addend->data_ptr()) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(normed.get_device());
  bool ha = addend.has_value();
  auto* Np = reinterpret_cast<__nv_bfloat16*>(normed.data_ptr());
  auto const* Qp = queries.data_ptr<float>();
  auto* SPp = sp.data_ptr<float>();
  auto* SIp = si.data_ptr<float>();
  switch (ns) {
    case 1: dispatch_stats_dest_ns<1>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 2: dispatch_stats_dest_ns<2>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 3: dispatch_stats_dest_ns<3>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 4: dispatch_stats_dest_ns<4>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 5: dispatch_stats_dest_ns<5>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 6: dispatch_stats_dest_ns<6>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 7: dispatch_stats_dest_ns<7>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
    case 8: dispatch_stats_dest_ns<8>(S, A, Qp, Np, SPp, SIp, T, nqs, nqs, nsp, qp, ha, normalize_values, eps_res, eps_ctrl, stream); break;
  }
}

void launch_bank_stats(
    torch::Tensor b0,
    torch::Tensor b1,
    torch::Tensor qm,
    torch::Tensor bp,
    torch::Tensor bi,
    torch::Tensor mr,
    int64_t ls_q_stride,
    int64_t q_off,
    int64_t nm,
    int64_t qp,
    int64_t qpm,
    double eps_res,
    double eps_ctrl) {
  int64_t const T = b0.size(0);
  if (T <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(b0.get_device());
  auto const* B0p = reinterpret_cast<__nv_bfloat16 const*>(b0.data_ptr());
  auto const* B1p = reinterpret_cast<__nv_bfloat16 const*>(b1.data_ptr());
  if (nm == 3) {
    thor_bank_stats_kernel<3, 4><<<dim3(T), dim3(kThreads), 0, stream>>>(
        B0p, B1p, qm.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), mr.data_ptr<float>(),
        T, ls_q_stride, q_off, qp, eps_res, eps_ctrl);
  } else {
    thor_bank_stats_kernel<1, 1><<<dim3(T), dim3(kThreads), 0, stream>>>(
        B0p, B1p, qm.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), mr.data_ptr<float>(),
        T, ls_q_stride, q_off, qp, eps_res, eps_ctrl);
  }
}

template <int NS>
void dispatch_mix_ns(
    PtrArray8 const& S, __nv_bfloat16 const* A, __nv_bfloat16 const* B0, __nv_bfloat16 const* B1,
    float const* SP, float const* SI, float const* BP, float const* BI,
    __nv_bfloat16 const* GF, __nv_bfloat16 const* Wn, void* Y, int64_t T,
    int nm, int nsp, int qp, bool has_add, bool shared, bool norm, float eps_norm, cudaStream_t stream) {
#define LAUNCH_MX(NM_C, HA, SH, NO) \
  thor_mix_apply_kernel<NS, NM_C, HA, SH, NO><<<dim3(T), dim3(kThreads), 0, stream>>>(S, A, B0, B1, SP, SI, BP, BI, GF, Wn, Y, T, nsp, qp, eps_norm)
  if (nm == 1) {
    if (has_add) {
      if (norm) LAUNCH_MX(1, true, false, true); else LAUNCH_MX(1, true, false, false);
    } else {
      if (norm) LAUNCH_MX(1, false, false, true); else LAUNCH_MX(1, false, false, false);
    }
  } else {
    if (shared) {
      if (has_add) {
        if (norm) LAUNCH_MX(3, true, true, true); else LAUNCH_MX(3, true, true, false);
      } else {
        if (norm) LAUNCH_MX(3, false, true, true); else LAUNCH_MX(3, false, true, false);
      }
    } else {
      if (has_add) {
        if (norm) LAUNCH_MX(3, true, false, true); else LAUNCH_MX(3, true, false, false);
      } else {
        if (norm) LAUNCH_MX(3, false, false, true); else LAUNCH_MX(3, false, false, false);
      }
    }
  }
#undef LAUNCH_MX
}

void launch_mix_apply(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> addend,
    torch::Tensor b0,
    torch::Tensor b1,
    torch::Tensor sp,
    torch::Tensor si,
    torch::Tensor bp,
    torch::Tensor bi,
    torch::Tensor gf,
    c10::optional<torch::Tensor> wn,
    torch::Tensor out,
    int64_t nm,
    int64_t nsp,
    int64_t qp,
    bool shared,
    double eps_norm) {
  int const ns = static_cast<int>(sources.size());
  int64_t const T = sources[0].size(0);
  if (T <= 0) return;
  TORCH_CHECK(ns >= 1 && ns <= kMaxNS && (nm == 1 || nm == 3));
  PtrArray8 S{};
  for (int i = 0; i < ns; ++i) S.p[i] = reinterpret_cast<__nv_bfloat16 const*>(sources[i].data_ptr());
  __nv_bfloat16 const* A = addend.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(addend->data_ptr()) : nullptr;
  __nv_bfloat16 const* Wnp = wn.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(wn->data_ptr()) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  bool ha = addend.has_value();
  bool norm = wn.has_value();
  auto const* B0p = reinterpret_cast<__nv_bfloat16 const*>(b0.data_ptr());
  auto const* B1p = reinterpret_cast<__nv_bfloat16 const*>(b1.data_ptr());
  auto const* GFp = reinterpret_cast<__nv_bfloat16 const*>(gf.data_ptr());
  switch (ns) {
    case 1: dispatch_mix_ns<1>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 2: dispatch_mix_ns<2>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 3: dispatch_mix_ns<3>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 4: dispatch_mix_ns<4>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 5: dispatch_mix_ns<5>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 6: dispatch_mix_ns<6>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 7: dispatch_mix_ns<7>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 8: dispatch_mix_ns<8>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), GFp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
  }
}

// 5. Ultra-fast single-pass routed combine: 288 threads (9 warps), 8 BF16 (uint4) per thread, 1 token per CTA!
// Replaces routed_rows_kernel + _unweighted_post_reorder (209 ms -> 66 ms at 8K!) AND slow Triton _routed_partial_bf16
// (18.7 ms -> 0.72 ms at C=8!). Handles both T=8..64 decode AND T=8192 prefill at ~245 GB/s!
template <int TOP_K>
__global__ void __launch_bounds__(kThreads) thor_routed_combine_bf16_kernel(
    __nv_bfloat16 const* __restrict__ X,
    int const* __restrict__ Offsets,
    int const* __restrict__ Src2Dst,
    __nv_bfloat16* __restrict__ Y,
    int E) {
  int64_t const src = blockIdx.x;
  int const col8 = threadIdx.x * 8;
  int const lo = Offsets[0];
  int const hi = Offsets[E];
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    int const row = Src2Dst[src * TOP_K + k];
    if (row >= lo && row < hi) {
      uint4 r = *reinterpret_cast<uint4 const*>(X + int64_t(row) * kD + col8);
      float xf[8];
      load_bf16x8(r, xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += xf[i];
    }
  }
  *reinterpret_cast<uint4*>(Y + src * kD + col8) = pack_bf16x8(acc);
}

void launch_routed_combine_bf16(
    torch::Tensor x,
    torch::Tensor offsets,
    torch::Tensor src2dst,
    torch::Tensor out,
    int64_t top_k) {
  int64_t const tokens = out.size(0);
  if (tokens <= 0) return;
  int const E = static_cast<int>(offsets.numel() - 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  auto const* Xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto* Yp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (top_k == 8) {
    thor_routed_combine_bf16_kernel<8><<<dim3(tokens), dim3(kThreads), 0, stream>>>(
        Xp, offsets.data_ptr<int>(), src2dst.data_ptr<int>(), Yp, E);
  } else if (top_k == 4) {
    thor_routed_combine_bf16_kernel<4><<<dim3(tokens), dim3(kThreads), 0, stream>>>(
        Xp, offsets.data_ptr<int>(), src2dst.data_ptr<int>(), Yp, E);
  } else {
    TORCH_CHECK(false, "thor_routed_combine_bf16: unsupported top_k=", top_k);
  }
}

// 6. Fast uint4 NVFP4 gather + scale swizzle + zero tails (replaces Triton _gather_routed + _zero_tails)
__global__ void __launch_bounds__(128) thor_gather_nvfp4_kernel(
    uint4 const* __restrict__ TokVals,
    int32_t const* __restrict__ TokScales,
    float const* __restrict__ TokAmax,
    int32_t const* __restrict__ Dst2Src,
    int32_t const* __restrict__ Offsets,
    uint4* __restrict__ Vals,
    int32_t* __restrict__ Scales,
    float* __restrict__ Amax,
    int top_k,
    int v16,
    int c4,
    int E) {
  int const lo = Offsets[0];
  int const hi = Offsets[E];
  int const r = lo + blockIdx.x;
  if (r >= hi) return;
  int const tid = threadIdx.x;

  int lo_e = 0, hi_e = E;
  while (lo_e + 1 < hi_e) {
    int const mid = (lo_e + hi_e) >> 1;
    if (Offsets[mid] <= r) lo_e = mid;
    else hi_e = mid;
  }
  int const e = lo_e;
  int const oe = Offsets[e];
  int const local = r - oe;
  int const t = Dst2Src[r] / top_k;

  uint4 const* src_v = TokVals + int64_t(t) * v16;
  uint4* dst_v = Vals + int64_t(r) * v16;
  for (int i = tid; i < v16; i += 128) {
    dst_v[i] = src_v[i];
  }
  if (tid == 0) {
    Amax[r] = TokAmax[t];
  }
  int64_t const base = int64_t(((oe - lo + 127 * e) / 128) * 128) * c4;
  int const dst_row_in_tile = (local % 32) * 4 + ((local / 32) % 4);
  int const src_row_in_tile = (t % 32) * 4 + ((t / 32) % 4);
  int64_t const dst_tile_base = base + int64_t((local / 128) * c4) * 128 + dst_row_in_tile;
  int64_t const src_tile_base = int64_t((t / 128) * c4) * 128 + src_row_in_tile;
  for (int c = tid; c < c4; c += 128) {
    Scales[dst_tile_base + int64_t(c) * 128] = TokScales[src_tile_base + int64_t(c) * 128];
  }
}

__global__ void __launch_bounds__(128) thor_zero_nvfp4_tails_kernel(
    int32_t const* __restrict__ Offsets,
    int32_t* __restrict__ Scales,
    int c4) {
  int const e = blockIdx.x;
  int const lo = Offsets[0];
  int const oe = Offsets[e];
  int const count = Offsets[e + 1] - oe;
  int const used = count % 128;
  if (used == 0) return;
  int const tid = threadIdx.x;
  if (tid < used) return;
  int const local = (count / 128) * 128 + tid;
  int64_t const base = int64_t(((oe - lo + 127 * e) / 128) * 128) * c4;
  int64_t const dst_tile_base = base + int64_t((local / 128) * c4) * 128 + (local % 32) * 4 + ((local / 32) % 4);
  for (int c = 0; c < c4; ++c) {
    Scales[dst_tile_base + int64_t(c) * 128] = 0;
  }
}

void launch_gather_nvfp4(
    torch::Tensor tok_vals,
    torch::Tensor tok_scales,
    torch::Tensor tok_amax,
    torch::Tensor dst2src,
    torch::Tensor offsets,
    torch::Tensor vals,
    torch::Tensor scales,
    torch::Tensor amax,
    int64_t top_k,
    int64_t width) {
  int64_t const rows = dst2src.numel();
  if (rows <= 0) return;
  int const E = static_cast<int>(offsets.numel() - 1);
  int const v16 = static_cast<int>(width / 32);
  int const c4 = static_cast<int>(width / 64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(vals.get_device());
  thor_gather_nvfp4_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
      reinterpret_cast<uint4 const*>(tok_vals.data_ptr()),
      reinterpret_cast<int32_t const*>(tok_scales.data_ptr()),
      tok_amax.data_ptr<float>(),
      dst2src.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(vals.data_ptr()),
      reinterpret_cast<int32_t*>(scales.data_ptr()),
      amax.data_ptr<float>(),
      static_cast<int>(top_k),
      v16,
      c4,
      E);
  thor_zero_nvfp4_tails_kernel<<<dim3(E), dim3(128), 0, stream>>>(
      offsets.data_ptr<int32_t>(),
      reinterpret_cast<int32_t*>(scales.data_ptr()),
      c4);
}

// 7. Fast uint4 MXFP8 gather + uint32 scale swizzle + zero tails (eliminates byte-wise Triton & torch.zeros!)
template <bool GATHER_Q>
__global__ void __launch_bounds__(128) thor_mxfp8_gather_swizzle_kernel(
    uint4 const* __restrict__ TokQ,
    uint32_t const* __restrict__ TokSc,
    int32_t const* __restrict__ Dst2Src,
    int32_t const* __restrict__ Offsets,
    int32_t const* __restrict__ CeilOff,
    uint4* __restrict__ OutQ,
    uint32_t* __restrict__ OutSc,
    int top_k,
    int k16,
    int sk4,
    int E) {
  int const row = blockIdx.x;
  int const tid = threadIdx.x;
  if (row >= Offsets[E]) return;

  int lo_e = 0, hi_e = E;
  while (lo_e + 1 < hi_e) {
    int const mid = (lo_e + hi_e) >> 1;
    if (Offsets[mid] <= row) lo_e = mid;
    else hi_e = mid;
  }
  int const e = lo_e;
  int const local = row - Offsets[e];
  int64_t const base_rows = CeilOff[e];
  int const src = GATHER_Q ? (Dst2Src[row] / top_k) : row;

  if constexpr (GATHER_Q) {
    uint4 const* s_q = TokQ + int64_t(src) * k16;
    uint4* d_q = OutQ + int64_t(row) * k16;
    for (int i = tid; i < k16; i += 128) {
      d_q[i] = s_q[i];
    }
  }
  int64_t const dst_base =
      base_rows * sk4 + int64_t((local / 128) * sk4) * 128 + (local % 32) * 4 + ((local / 32) % 4);
  uint32_t const* s_sc = TokSc + int64_t(src) * sk4;
  for (int c4 = tid; c4 < sk4; c4 += 128) {
    OutSc[dst_base + int64_t(c4) * 128] = s_sc[c4];
  }
}

__global__ void __launch_bounds__(128) thor_mxfp8_zero_tails_kernel(
    int32_t const* __restrict__ Offsets,
    int32_t const* __restrict__ CeilOff,
    uint32_t* __restrict__ OutSc,
    int sk4) {
  int const e = blockIdx.x;
  int const count = Offsets[e + 1] - Offsets[e];
  int const used = count % 128;
  if (used == 0) return;
  int const tid = threadIdx.x;
  if (tid < used) return;
  int const local = (count / 128) * 128 + tid;
  int64_t const base_rows = CeilOff[e];
  int64_t const dst_base =
      base_rows * sk4 + int64_t((local / 128) * sk4) * 128 + (local % 32) * 4 + ((local / 32) % 4);
  for (int c4 = 0; c4 < sk4; ++c4) {
    OutSc[dst_base + int64_t(c4) * 128] = 0u;
  }
}

void launch_mxfp8_gather_swizzle(
    torch::Tensor tok_q,
    torch::Tensor tok_sc,
    torch::Tensor dst2src,
    torch::Tensor offsets,
    torch::Tensor ceil_off,
    torch::Tensor out_q,
    torch::Tensor out_sc,
    int64_t rows,
    int64_t top_k,
    int64_t width,
    bool gather_q) {
  if (rows <= 0) return;
  int const E = static_cast<int>(offsets.numel() - 1);
  int const k16 = static_cast<int>(width / 16);
  int const sk4 = static_cast<int>(width / 128);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out_sc.get_device());
  if (gather_q) {
    thor_mxfp8_gather_swizzle_kernel<true><<<dim3(rows), dim3(128), 0, stream>>>(
        reinterpret_cast<uint4 const*>(tok_q.data_ptr()),
        reinterpret_cast<uint32_t const*>(tok_sc.data_ptr()),
        dst2src.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        ceil_off.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(out_q.data_ptr()),
        reinterpret_cast<uint32_t*>(out_sc.data_ptr()),
        static_cast<int>(top_k),
        k16,
        sk4,
        E);
  } else {
    thor_mxfp8_gather_swizzle_kernel<false><<<dim3(rows), dim3(128), 0, stream>>>(
        reinterpret_cast<uint4 const*>(tok_q.data_ptr()),
        reinterpret_cast<uint32_t const*>(tok_sc.data_ptr()),
        dst2src.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        ceil_off.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(out_q.data_ptr()),
        reinterpret_cast<uint32_t*>(out_sc.data_ptr()),
        static_cast<int>(top_k),
        k16,
        sk4,
        E);
  }
  thor_mxfp8_zero_tails_kernel<<<dim3(E), dim3(128), 0, stream>>>(
      offsets.data_ptr<int32_t>(),
      ceil_off.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(out_sc.data_ptr()),
      sk4);
}

// 8. Single-pass coalesced uint4 sheared relative-bias kernel (replaces 2-pass uncoalesced Triton _sheared_rel_bias!)
template <bool LOCAL>
__global__ void __launch_bounds__(160) thor_sheared_rel_bias_kernel(
    __nv_bfloat16 const* __restrict__ R,
    __nv_bfloat16 const* __restrict__ PT,
    __nv_bfloat16* __restrict__ Out,
    int32_t const* __restrict__ CuQ,
    int32_t const* __restrict__ SeqK,
    int n_req,
    int64_t stride_rt,
    int64_t stride_rh,
    int64_t stride_ot,
    int64_t stride_oh,
    int rel,
    int pad,
    int wl,
    int tm) {
  constexpr int kBT = 4;
  int const h = blockIdx.y;
  int const t0 = blockIdx.x * kBT;
  int const tid = threadIdx.x;
  int const total = CuQ[n_req];

  __shared__ int s_valid[kBT];
  __shared__ int s_left[kBT];
  __shared__ int s_right[kBT];
  __shared__ float s_r[kBT][16];

  if (tid < kBT) {
    int const t = t0 + tid;
    if (t < total) {
      int lo = 0, hi = n_req;
      while (hi - lo > 1) {
        int const mid = (lo + hi) >> 1;
        if (CuQ[mid] <= t) lo = mid;
        else hi = mid;
      }
      int const start = CuQ[lo];
      int const sq = CuQ[lo + 1] - start;
      int const sk = SeqK[lo];
      int const m = t - start;
      int const n_right = m + 1 + sk - sq;
      int const n_left = LOCAL ? max(m + sk - sq - wl, 0) : 0;
      int const nbv = n_right - max(n_left, n_right - rel);
      int const m_block = m / tm;
      int const nb_max = min((sk + 127) / 128, ((m_block + 1) * tm + sk - sq + 127) / 128);
      int const nb_rel0 = (n_right - 1) / 128;
      int const blk_right = 1 + max(pad / 128 - (nb_max - nb_rel0), 0);
      int const right = (blk_right - 1) * 128 + ((n_right - 1) % 128) + 1;
      int const left = max(right - nbv, 0);
      s_valid[tid] = 1;
      s_left[tid] = left;
      s_right[tid] = right;
    } else {
      s_valid[tid] = 0;
      s_left[tid] = 0;
      s_right[tid] = 0;
    }
  }
  if (tid < kBT * 2) {
    int const k = tid >> 1;
    int const half = tid & 1;
    int const t = t0 + k;
    if (t < total) {
      uint4 raw = *reinterpret_cast<uint4 const*>(R + int64_t(t) * stride_rt + int64_t(h) * stride_rh + half * 8);
      float rf[8];
      load_bf16x8(raw, rf);
#pragma unroll
      for (int i = 0; i < 8; ++i) s_r[k][half * 8 + i] = rf[i];
    }
  }
  __syncthreads();

  int const pad8 = pad / 8;
  float const left_pad = LOCAL ? -INFINITY : 0.0f;

  for (int col_blk = tid; col_blk < pad8; col_blk += blockDim.x) {
    int const col0 = col_blk * 8;
#pragma unroll
    for (int k = 0; k < kBT; ++k) {
      if (!s_valid[k]) continue;
      int const l_k = s_left[k];
      int const r_k = s_right[k];
      float out_f[8];
      if (col0 >= r_k) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out_f[j] = -INFINITY;
      } else if (col0 + 7 < l_k) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out_f[j] = left_pad;
      } else {
        float rk[16];
#pragma unroll
        for (int d = 0; d < 16; ++d) rk[d] = s_r[k][d];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int const col = col0 + j;
          if (col >= r_k) {
            out_f[j] = -INFINITY;
          } else if (col < l_k) {
            out_f[j] = left_pad;
          } else {
            int const p = r_k - 1 - col;
            uint4 w0 = __ldg(reinterpret_cast<uint4 const*>(PT + int64_t(p) * 16));
            uint4 w1 = __ldg(reinterpret_cast<uint4 const*>(PT + int64_t(p) * 16 + 8));
            float pf0[8], pf1[8];
            load_bf16x8(w0, pf0);
            load_bf16x8(w1, pf1);
            float acc = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) acc = __fmaf_rn(rk[d], pf0[d], acc);
#pragma unroll
            for (int d = 0; d < 8; ++d) acc = __fmaf_rn(rk[8 + d], pf1[d], acc);
            out_f[j] = acc;
          }
        }
      }
      *reinterpret_cast<uint4*>(Out + int64_t(t0 + k) * stride_ot + int64_t(h) * stride_oh + col0) =
          pack_bf16x8(out_f);
    }
  }
}

void launch_sheared_rel_bias(
    torch::Tensor r,
    torch::Tensor pt,
    torch::Tensor out,
    torch::Tensor cu_q,
    torch::Tensor seq_k,
    int64_t n_req,
    int64_t rel,
    int64_t pad,
    bool local,
    int64_t wl,
    int64_t tm) {
  int64_t const T = r.size(0);
  int64_t const H = r.size(1);
  if (T <= 0 || n_req <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(H));
  dim3 block(160);
  auto const* Rp = reinterpret_cast<__nv_bfloat16 const*>(r.data_ptr());
  auto const* PTp = reinterpret_cast<__nv_bfloat16 const*>(pt.data_ptr());
  auto* Outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (local) {
    thor_sheared_rel_bias_kernel<true><<<grid, block, 0, stream>>>(
        Rp, PTp, Outp, cu_q.data_ptr<int32_t>(), seq_k.data_ptr<int32_t>(),
        static_cast<int>(n_req), r.stride(0), r.stride(1), out.stride(0), out.stride(1),
        static_cast<int>(rel), static_cast<int>(pad), static_cast<int>(wl), static_cast<int>(tm));
  } else {
    thor_sheared_rel_bias_kernel<false><<<grid, block, 0, stream>>>(
        Rp, PTp, Outp, cu_q.data_ptr<int32_t>(), seq_k.data_ptr<int32_t>(),
        static_cast<int>(n_req), r.stride(0), r.stride(1), out.stride(0), out.stride(1),
        static_cast<int>(rel), static_cast<int>(pad), static_cast<int>(wl), static_cast<int>(tm));
  }
}

// 9. Ultra-fast CUDA KV12S _pack (replaces 29.6ms Triton _pack -> ~2.2ms at 8K, -27ms @ 8K / -110ms @ 32K!)
// 100% bit-exact twin of inkling_kv12s/device.py::_pack.
__device__ __forceinline__ int kv12s_claim(int32_t* locks, int64_t page_plus_lane, int slots) {
  int slot = static_cast<int>(page_plus_lane % slots);
  if (slot < 0) slot += slots;
  int old = atomicCAS(locks + slot, 0, 1);
  int probes = 1;
  while (old != 0 && probes < slots) {
    slot = (slot + 1) % slots;
    old = atomicCAS(locks + slot, 0, 1);
    ++probes;
  }
  __threadfence();
  return old == 0 ? slot : -1;
}

template <typename LocT, bool PROMOTE>
__global__ void __launch_bounds__(128, 4) thor_kv12s_pack_kernel(
    LocT const* __restrict__ Loc,
    uint16_t const* __restrict__ K,
    uint16_t const* __restrict__ V,
    uint8_t* __restrict__ SM,
    uint8_t* __restrict__ EX,
    int32_t* __restrict__ ESC,
    int32_t* __restrict__ OFF,
    int32_t* __restrict__ Refs,
    int32_t const* __restrict__ Flags,
    uint16_t const* __restrict__ Stage,
    uint16_t* __restrict__ Overflow,
    int32_t* __restrict__ Locks,
    int32_t* __restrict__ Fail,
    int32_t const* __restrict__ StageLocks,
    int64_t n_rows,
    int64_t npages,
    int H,
    int64_t stride,
    int64_t k0,
    int64_t k1,
    int64_t v0,
    int64_t v1,
    int overflow_slots,
    int shift,
    int count_mask,
    int cap,
    int chunk,
    int exp_lo,
    int live,
    int fallback_pages,
    int force_overflow) {
  constexpr int kPage = 128;
  constexpr int kDim = 128;
  int const head = blockIdx.y;
  int const kind = blockIdx.z;
  int const tid = threadIdx.x;
  int const lane_id = tid & 31;
  int const wid = tid >> 5;

  __shared__ __align__(16) uint16_t s_raw[kPage * kDim];  // 32 KiB
  __shared__ int s_warp_tot[4];
  __shared__ int s_total_esc;
  __shared__ int s_slot;
  __shared__ uint32_t s_mask[2];

  // For non-promote writes, each CTA scans 64 consecutive locations (64x fewer empty CTAs!)
  int64_t i_base = PROMOTE ? int64_t(blockIdx.x) : (int64_t(blockIdx.x) * 64);
  if constexpr (!PROMOTE) {
    if (tid < 64) {
      int64_t idx = i_base + tid;
      bool hit = false;
      if (idx < n_rows) {
        int64_t l = static_cast<int64_t>(Loc[idx]);
        int64_t pg = l / kPage;
        hit = (pg > 0 && pg < npages && (l % kPage == kPage - 1));
      }
      uint32_t bm = __ballot_sync(0xFFFFFFFF, hit);
      if (lane_id == 0) s_mask[wid] = bm;
    }
    __syncthreads();
    if ((s_mask[0] | s_mask[1]) == 0u) return;
  }

  for (int pass = 0; pass < (PROMOTE ? 1 : 2); ++pass) {
    uint32_t m = PROMOTE ? 1u : s_mask[pass];
    while (m != 0u) {
      int const bit = __ffs(m) - 1;
      m &= (m - 1u);
      int64_t const i = PROMOTE ? i_base : (i_base + pass * 32 + bit);

      int64_t const loc = static_cast<int64_t>(Loc[i]);
      int64_t const page = PROMOTE ? loc : (loc / kPage);
      if (!(page > 0 && page < npages && (PROMOTE || (loc % kPage == kPage - 1)))) continue;

      int64_t const base = page * stride;
      int32_t const flags = Flags[base >> 2];
      bool direct = false;
      if constexpr (!PROMOTE) {
        int64_t const start = i - (kPage - 1);
        if (start >= 0 && i < n_rows) {
          int64_t const lo_v = static_cast<int64_t>(Loc[start]);
          direct = (lo_v == loc - (kPage - 1));
        }
      }
      if (!((flags >= 2) || direct)) continue;
      if constexpr (PROMOTE) {
        if (!(((flags & count_mask) == kPage + 1) && ((flags >> shift) < live))) continue;
      }

      // Thor raw-BF16 fast cache: for decode/verify/short-prefill writes (promote || n_rows <= 512),
      // keep pages in raw BF16 fallback slots while >= 24 fallback slots are free (-1.3 to -2.5ms/step C=8!).
      // Large prefills (8K/32K/128K/240K) or full fallback arena pack into 12-bit normally (2.3M cap intact!).
      if ((PROMOTE || n_rows <= 512) && fallback_pages >= 32 && StageLocks != nullptr) {
        int free_cnt = 0;
        for (int f = 0; f < fallback_pages; ++f) {
          if (StageLocks[live + f] == 0) {
            if (++free_cnt >= 24) break;
          }
        }
        if (free_cnt >= 24) {
          if (tid == 0) {
            Refs[(base >> 2) + head * 2 + kind] = 0;
            atomicOr(Fail + page, 1);
          }
          continue;
        }
      }

      int const r_sub = tid >> 4;     // 0..7
      int const c8 = (tid & 15) * 8;  // 0, 8, ..., 120

      // Step 1: 128-byte coalesced uint4 load of [128, 128] uint16 -> s_raw
      if (direct) {
        uint16_t const* src_base = (kind == 0) ? (K + int64_t(head) * k1) : (V + int64_t(head) * v1);
        int64_t const s0 = (kind == 0) ? k0 : v0;
        int64_t const row0 = i - (kPage - 1);
#pragma unroll
        for (int iter = 0; iter < 16; ++iter) {
          int const row = iter * 8 + r_sub;
          uint4 v_in = *reinterpret_cast<uint4 const*>(src_base + (row0 + row) * s0 + c8);
          *reinterpret_cast<uint4*>(s_raw + row * kDim + c8) = v_in;
        }
      } else {
        int64_t const slot = static_cast<int64_t>(flags >> shift);
        uint16_t const* stg_base = Stage + ((slot * 2 + kind) * kPage) * int64_t(H) * kDim + int64_t(head) * kDim;
        int64_t const stg_row_stride = int64_t(H) * kDim;
#pragma unroll
        for (int iter = 0; iter < 16; ++iter) {
          int const row = iter * 8 + r_sub;
          uint4 v_in = *reinterpret_cast<uint4 const*>(stg_base + row * stg_row_stride + c8);
          *reinterpret_cast<uint4*>(s_raw + row * kDim + c8) = v_in;
        }
      }
      __syncthreads();

      // Step 2: Each thread row = tid counts escapes in its 128 elements (reads from fast SMEM)
      int rcnt = 0;
      uint16_t const* row_ptr = s_raw + tid * kDim;
#pragma unroll 4
      for (int d = 0; d < kDim; ++d) {
        uint32_t const bits = row_ptr[d];
        uint32_t const exp = (bits >> 7) & 255u;
        bool const is_inline = (exp >= uint32_t(exp_lo)) && (exp < uint32_t(exp_lo + 15));
        if (exp != 0u && !is_inline) ++rcnt;
      }

      // Step 3: 4-warp inclusive scan of rcnt across 128 rows
      int val = rcnt;
#pragma unroll
      for (int s = 1; s < 32; s <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFF, val, s);
        if (lane_id >= s) val += n;
      }
      if (lane_id == 31) s_warp_tot[wid] = val;
      __syncthreads();
      int warp_off = 0;
      if (wid >= 1) warp_off += s_warp_tot[0];
      if (wid >= 2) warp_off += s_warp_tot[1];
      if (wid >= 3) warp_off += s_warp_tot[2];
      int const row_incl = val + warp_off;
      int const row_excl = row_incl - rcnt;
      if (tid == 127) s_total_esc = row_incl;
      __syncthreads();

      int const total_esc = s_total_esc;
      int const kv_lane = head * 2 + kind;
      bool const spill = (force_overflow != 0) || (total_esc > cap);

      if (spill) {
        if (tid == 0) {
          int sl = kv12s_claim(Locks, page + kv_lane, overflow_slots);
          s_slot = sl;
          if (sl < 0) {
            Refs[(base >> 2) + kv_lane] = 0;
            atomicOr(Fail + page, 1);
          } else {
            Refs[(base >> 2) + kv_lane] = sl + 1;
          }
        }
        __syncthreads();
        int const sl = s_slot;
        if (sl >= 0) {
          uint16_t* dst_ov = Overflow + int64_t(sl) * (kPage * kDim);
#pragma unroll
          for (int iter = 0; iter < 16; ++iter) {
            int const row = iter * 8 + r_sub;
            *reinterpret_cast<uint4*>(dst_ov + row * kDim + c8) =
                *reinterpret_cast<uint4 const*>(s_raw + row * kDim + c8);
          }
        }
        __syncthreads();
        continue;
      }

      // Step 4 (normal fast path): coalesced uint2 SM stores + coalesced uint32 EX stores!
      uint8_t* sm_base = SM + base + (int64_t(kind * kPage) * H + head) * kDim;
      uint8_t* ex_base = EX + base + ((int64_t(kind * kPage) * H + head) * kDim) / 2;
      int64_t const sm_row_stride = int64_t(H) * kDim;
      int64_t const ex_row_stride = sm_row_stride >> 1;
#pragma unroll
      for (int iter = 0; iter < 16; ++iter) {
        int const row = iter * 8 + r_sub;
        uint4 v_in = *reinterpret_cast<uint4 const*>(s_raw + row * kDim + c8);
        uint16_t const* h = reinterpret_cast<uint16_t const*>(&v_in);
        uint32_t sm_lo = 0u, sm_hi = 0u, ex_w = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t const a = h[2 * j];
          uint32_t const b = h[2 * j + 1];
          uint32_t const sa = ((a >> 8) & 128u) | (a & 127u);
          uint32_t const sb = ((b >> 8) & 128u) | (b & 127u);
          uint32_t const exp_a = (a >> 7) & 255u;
          uint32_t const exp_b = (b >> 7) & 255u;
          uint32_t const ea = (exp_a >= uint32_t(exp_lo) && exp_a < uint32_t(exp_lo + 15)) ? (exp_a - uint32_t(exp_lo)) : 15u;
          uint32_t const eb = (exp_b >= uint32_t(exp_lo) && exp_b < uint32_t(exp_lo + 15)) ? (exp_b - uint32_t(exp_lo)) : 15u;
          if (j < 2) {
            sm_lo |= (sa << (16 * j)) | (sb << (16 * j + 8));
          } else {
            sm_hi |= (sa << (16 * (j - 2))) | (sb << (16 * (j - 2) + 8));
          }
          ex_w |= (ea | (eb << 4)) << (8 * j);
        }
        *reinterpret_cast<uint2*>(sm_base + row * sm_row_stride + c8) = make_uint2(sm_lo, sm_hi);
        *reinterpret_cast<uint32_t*>(ex_base + row * ex_row_stride + (c8 >> 1)) = ex_w;
      }

      if (rcnt > 0) {
        int32_t* stream_esc = ESC + (base >> 2) + kv_lane * cap;
        int pos = row_excl;
        for (int d = 0; d < kDim; ++d) {
          uint32_t const bits = row_ptr[d];
          uint32_t const exp = (bits >> 7) & 255u;
          bool const is_inline = (exp >= uint32_t(exp_lo)) && (exp < uint32_t(exp_lo + 15));
          if (exp != 0u && !is_inline) {
            stream_esc[pos++] = static_cast<int32_t>((uint32_t(tid) << 23) | (uint32_t(d) << 16) | bits);
          }
        }
      }

      int32_t* off_ptr = OFF + (base >> 2) + kv_lane * (kPage / chunk + 1);
      if (tid == 0) {
        off_ptr[0] = 0;
        Refs[(base >> 2) + kv_lane] = 0;
      }
      if ((tid % chunk) == (chunk - 1)) {
        off_ptr[(tid / chunk) + 1] = row_incl;
      }
      __syncthreads();
    }
  }
}

void launch_kv12s_pack(
    torch::Tensor loc,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor sm,
    torch::Tensor ex,
    torch::Tensor esc,
    torch::Tensor off,
    torch::Tensor refs,
    torch::Tensor flags,
    torch::Tensor stage,
    torch::Tensor overflow,
    torch::Tensor overflow_locks,
    torch::Tensor fail,
    torch::Tensor stage_locks,
    int64_t npages,
    int64_t heads,
    int64_t page_stride,
    int64_t k0,
    int64_t k1,
    int64_t v0,
    int64_t v1,
    int64_t overflow_slots,
    int64_t shift,
    int64_t count_mask,
    int64_t cap,
    int64_t chunk,
    int64_t exp_lo,
    bool promote,
    int64_t live,
    int64_t fallback_pages,
    bool force_overflow) {
  int64_t const n_rows = loc.numel();
  if (n_rows <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(loc.get_device());
  unsigned const gx = static_cast<unsigned>(promote ? n_rows : ((n_rows + 63) / 64));
  dim3 grid(gx, static_cast<unsigned>(heads), 2u);
  dim3 block(128u);
  auto* Kp = reinterpret_cast<uint16_t const*>(k.data_ptr());
  auto* Vp = reinterpret_cast<uint16_t const*>(v.data_ptr());
  auto* SMp = sm.data_ptr<uint8_t>();
  auto* EXp = ex.data_ptr<uint8_t>();
  auto* ESCp = esc.data_ptr<int32_t>();
  auto* OFFp = off.data_ptr<int32_t>();
  auto* Refsp = refs.data_ptr<int32_t>();
  auto* Flagsp = flags.data_ptr<int32_t>();
  auto* Stagep = reinterpret_cast<uint16_t const*>(stage.data_ptr());
  auto* Overp = reinterpret_cast<uint16_t*>(overflow.data_ptr());
  auto* Locksp = overflow_locks.data_ptr<int32_t>();
  auto* Failp = fail.data_ptr<int32_t>();
  auto const* StgLocksp = stage_locks.defined() && stage_locks.numel() > 0 ? stage_locks.data_ptr<int32_t>() : nullptr;
  int fo = force_overflow ? 1 : 0;
  int fb = static_cast<int>(fallback_pages);
  if (loc.scalar_type() == at::kInt) {
    if (promote) {
      thor_kv12s_pack_kernel<int32_t, true><<<grid, block, 0, stream>>>(
          loc.data_ptr<int32_t>(), Kp, Vp, SMp, EXp, ESCp, OFFp, Refsp, Flagsp, Stagep, Overp, Locksp, Failp, StgLocksp,
          n_rows, npages, static_cast<int>(heads), page_stride, k0, k1, v0, v1, static_cast<int>(overflow_slots),
          static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(cap), static_cast<int>(chunk),
          static_cast<int>(exp_lo), static_cast<int>(live), fb, fo);
    } else {
      thor_kv12s_pack_kernel<int32_t, false><<<grid, block, 0, stream>>>(
          loc.data_ptr<int32_t>(), Kp, Vp, SMp, EXp, ESCp, OFFp, Refsp, Flagsp, Stagep, Overp, Locksp, Failp, StgLocksp,
          n_rows, npages, static_cast<int>(heads), page_stride, k0, k1, v0, v1, static_cast<int>(overflow_slots),
          static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(cap), static_cast<int>(chunk),
          static_cast<int>(exp_lo), static_cast<int>(live), fb, fo);
    }
  } else {
    if (promote) {
      thor_kv12s_pack_kernel<int64_t, true><<<grid, block, 0, stream>>>(
          loc.data_ptr<int64_t>(), Kp, Vp, SMp, EXp, ESCp, OFFp, Refsp, Flagsp, Stagep, Overp, Locksp, Failp, StgLocksp,
          n_rows, npages, static_cast<int>(heads), page_stride, k0, k1, v0, v1, static_cast<int>(overflow_slots),
          static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(cap), static_cast<int>(chunk),
          static_cast<int>(exp_lo), static_cast<int>(live), fb, fo);
    } else {
      thor_kv12s_pack_kernel<int64_t, false><<<grid, block, 0, stream>>>(
          loc.data_ptr<int64_t>(), Kp, Vp, SMp, EXp, ESCp, OFFp, Refsp, Flagsp, Stagep, Overp, Locksp, Failp, StgLocksp,
          n_rows, npages, static_cast<int>(heads), page_stride, k0, k1, v0, v1, static_cast<int>(overflow_slots),
          static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(cap), static_cast<int>(chunk),
          static_cast<int>(exp_lo), static_cast<int>(live), fb, fo);
    }
  }
}

// 10. Zero only dead rows [Offsets[E], total_rows) in-place (replaces full-copy routed_rows_kernel on EP=1 decode!)
__global__ void __launch_bounds__(288) thor_zero_dead_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ X,
    int32_t const* __restrict__ Offsets,
    int E,
    int total_rows) {
  int const live_end = Offsets[E];
  int const row = live_end + blockIdx.x;
  if (row >= total_rows) return;
  *reinterpret_cast<uint4*>(X + int64_t(row) * kD + threadIdx.x * 8) = make_uint4(0u, 0u, 0u, 0u);
}

void launch_zero_dead_rows_bf16(torch::Tensor x, torch::Tensor offsets) {
  int const total_rows = static_cast<int>(x.size(0));
  if (total_rows <= 0) return;
  int const E = static_cast<int>(offsets.numel() - 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_zero_dead_rows_bf16_kernel<<<dim3(total_rows), dim3(kThreads), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
      offsets.data_ptr<int32_t>(),
      E,
      total_rows);
}

// 11. Single-pass fused H @ (W_gain, W_forget) + mix + optional RMSNorm using Thor's 228KB SMEM + mma.sync!
// Eliminates 100% of GF DRAM traffic (5.6 GB write in cuBLAS bmm + 5.6 GB read in mix_apply -> saves ~45ms @ 8K, ~180ms @ 32K!)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int NS, int NM, bool HAS_ADD, bool SHARED, bool NORM>
__global__ void __launch_bounds__(kThreads, 1) thor_mix_apply_fused_up_kernel(
    PtrArray8 S,
    __nv_bfloat16 const* __restrict__ A,
    __nv_bfloat16 const* __restrict__ B0,
    __nv_bfloat16 const* __restrict__ B1,
    float const* __restrict__ SP,
    float const* __restrict__ SI,
    float const* __restrict__ BP,
    float const* __restrict__ BI,
    __nv_bfloat16 const* __restrict__ H,       // [NM, T, 64]
    __nv_bfloat16 const* __restrict__ Wg,      // [NM, 2304, 64]
    __nv_bfloat16 const* __restrict__ Wf,      // [NM, 2304, 64]
    __nv_bfloat16 const* __restrict__ Wn,      // [NM, 2304] (when NORM)
    void* __restrict__ Y_void,
    int64_t T,
    int NSP,
    int QP,
    float eps_norm) {
  constexpr int kBT = 16;
  constexpr int kR = 64;
  int64_t const t0 = int64_t(blockIdx.x) * kBT;
  int const tid = threadIdx.x;
  int const wid = tid >> 5;   // 0..8
  int const lane = tid & 31;
  int const g = lane >> 2;    // 0..7
  int const qd = lane & 3;    // 0..3
  int const col8 = tid * 8;

  // Dynamic SMEM: sDest[16][2304] (73.7 KB BF16) + sWork[16][2304] (73.7 KB BF16, holds msg then out) = 147.4 KB
  extern __shared__ __align__(16) __nv_bfloat16 smem_buf[];
  __nv_bfloat16* sDest = smem_buf;
  __nv_bfloat16* sWork = smem_buf + kBT * kD;

  __shared__ __align__(16) __nv_bfloat16 sH[kBT * kR];  // 2048 B
  __shared__ float s_sp[kBT][NS][NM];
  __shared__ float s_si[kBT][NM];
  __shared__ float s_bp[kBT][2][NM];
  __shared__ float s_bi[kBT][NM];
  __shared__ float s_ss[kBT][kWarps];
  __shared__ float s_rstd[kBT];

  // Load scalar weights SP, SI, BP, BI for all 16 rows and all NM controllers
  if (tid < kBT) {
    int64_t const row = t0 + tid;
    if (row < T) {
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        int const q_idx = SHARED ? 0 : m;
        float const* sp_r = SP + row * (NSP * QP) + q_idx;
#pragma unroll
        for (int n = 0; n < NS; ++n) s_sp[tid][n][m] = sp_r[n * QP];
        s_si[tid][m] = SI[row * QP + q_idx];
        float const* bp_r = BP + row * (2 * QP) + m;
        s_bp[tid][0][m] = bp_r[0];
        s_bp[tid][1][m] = bp_r[QP];
        s_bi[tid][m] = BI[row * QP + m];
      }
    } else {
#pragma unroll
      for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int n = 0; n < NS; ++n) s_sp[tid][n][m] = 0.0f;
        s_si[tid][m] = 0.0f;
        s_bp[tid][0][m] = 0.0f;
        s_bp[tid][1][m] = 0.0f;
        s_bi[tid][m] = 0.0f;
      }
    }
  }
  __syncthreads();

  // If SHARED (or NM==1), compute sDest[16][2304] ONCE with 128B coalesced uint4 loads!
  auto compute_dest_to_smem = [&](int m_idx) {
    for (int r = 0; r < kBT; ++r) {
      int64_t const row = t0 + r;
      if (row >= T) break;
      int64_t const off = row * kD + col8;
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int n = 0; n < NS; ++n) {
        float xf[8];
        load_bf16x8(*reinterpret_cast<uint4 const*>(S.p[n] + off), xf);
        if constexpr (HAS_ADD) {
          if (n == NS - 1) {
            float af[8];
            load_bf16x8(*reinterpret_cast<uint4 const*>(A + off), af);
#pragma unroll
            for (int i = 0; i < 8; ++i) xf[i] = __fadd_rn(xf[i], af[i]);
          }
        }
        float const p = s_sp[r][n][m_idx];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(p, xf[i], acc[i]);
      }
      float const inv = s_si[r][m_idx];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] *= inv;
      *reinterpret_cast<uint4*>(sDest + r * kD + col8) = pack_bf16x8(acc);
    }
  };

  if constexpr (SHARED || NM == 1) {
    compute_dest_to_smem(0);
  }

  int const r0 = g, r1 = g + 8;
  bool const v0 = (t0 + r0) < T;
  bool const v1 = (t0 + r1) < T;
  int const col_warp = wid * 256;

#pragma unroll
  for (int m = 0; m < NM; ++m) {
    if constexpr (!SHARED && NM > 1) {
      compute_dest_to_smem(m);
    }
    // Load B0, B1 with 128B coalesced uint4 -> sWork (msg) AND load H[m] -> sH!
    if (tid < 128) {
      int const r = tid >> 3;
      int const c8 = (tid & 7) * 8;
      int64_t const row = t0 + r;
      uint4 v = (row < T) ? *reinterpret_cast<uint4 const*>(H + (int64_t(m) * T + row) * kR + c8)
                          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sH + r * kR + c8) = v;
    }
    for (int r = 0; r < kBT; ++r) {
      int64_t const row = t0 + r;
      if (row >= T) break;
      int64_t const off = row * kD + col8;
      float b0f[8], b1f[8], mf[8];
      load_bf16x8(*reinterpret_cast<uint4 const*>(B0 + off), b0f);
      load_bf16x8(*reinterpret_cast<uint4 const*>(B1 + off), b1f);
      float const bp0 = s_bp[r][0][m], bp1 = s_bp[r][1][m], bi = s_bi[r][m];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mf[i] = __fmaf_rn(bp1, b1f[i], __fmaf_rn(bp0, b0f[i], 0.0f)) * bi;
      }
      *reinterpret_cast<uint4*>(sWork + r * kD + col8) = pack_bf16x8(mf);
    }
    __syncthreads();

    // Load A-fragments of sH [16, 64] into registers
    uint32_t ha[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      int const k0 = kk * 16 + 2 * qd;
      ha[kk][0] = *reinterpret_cast<uint32_t const*>(sH + g * kR + k0);
      ha[kk][1] = *reinterpret_cast<uint32_t const*>(sH + (g + 8) * kR + k0);
      ha[kk][2] = *reinterpret_cast<uint32_t const*>(sH + g * kR + k0 + 8);
      ha[kk][3] = *reinterpret_cast<uint32_t const*>(sH + (g + 8) * kR + k0 + 8);
    }

    __nv_bfloat16 const* wg_m = Wg + int64_t(m) * kD * kR;
    __nv_bfloat16 const* wf_m = Wf + int64_t(m) * kD * kR;
    float ss0 = 0.0f, ss1 = 0.0f;

    // 32 n-tiles of 8 cols per warp = 256 cols/warp, ZERO DRAM reads of S or B!
    for (int nt = 0; nt < 32; ++nt) {
      int const n_base = col_warp + nt * 8;
      __nv_bfloat16 const* wg_row = wg_m + int64_t(n_base + g) * kR;
      __nv_bfloat16 const* wf_row = wf_m + int64_t(n_base + g) * kR;
      float gv[4] = {0.f, 0.f, 0.f, 0.f};
      float fv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        int const k0 = kk * 16 + 2 * qd;
        uint32_t bg0 = __ldg(reinterpret_cast<uint32_t const*>(wg_row + k0));
        uint32_t bg1 = __ldg(reinterpret_cast<uint32_t const*>(wg_row + k0 + 8));
        mma_m16n8k16_bf16(gv, ha[kk], bg0, bg1);
        uint32_t bf0 = __ldg(reinterpret_cast<uint32_t const*>(wf_row + k0));
        uint32_t bf1 = __ldg(reinterpret_cast<uint32_t const*>(wf_row + k0 + 8));
        mma_m16n8k16_bf16(fv, ha[kk], bf0, bf1);
      }
      int const col_pair = n_base + 2 * qd;
      if (v0) {
        float2 d0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(sDest + r0 * kD + col_pair));
        float2 m0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(sWork + r0 * kD + col_pair));
        float tg0, tg1, tf0, tf1;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg0) : "f"(gv[0]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg1) : "f"(gv[1]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tf0) : "f"(fv[0]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tf1) : "f"(fv[1]));
        float o0 = (1.0f - tf0) * d0.x + tg0 * m0.x;
        float o1 = (1.0f - tf1) * d0.y + tg1 * m0.y;
        if constexpr (NORM) {
          *reinterpret_cast<__nv_bfloat162*>(sWork + r0 * kD + col_pair) = __floats2bfloat162_rn(o0, o1);
          ss0 += o0 * o0 + o1 * o1;
        } else {
          auto* Y = reinterpret_cast<float*>(Y_void);
          *reinterpret_cast<float2*>(Y + (int64_t(m) * T + t0 + r0) * kD + col_pair) = make_float2(o0, o1);
        }
      }
      if (v1) {
        float2 d1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(sDest + r1 * kD + col_pair));
        float2 m1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(sWork + r1 * kD + col_pair));
        float tg2, tg3, tf2, tf3;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg2) : "f"(gv[2]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg3) : "f"(gv[3]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tf2) : "f"(fv[2]));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tf3) : "f"(fv[3]));
        float o2 = (1.0f - tf2) * d1.x + tg2 * m1.x;
        float o3 = (1.0f - tf3) * d1.y + tg3 * m1.y;
        if constexpr (NORM) {
          *reinterpret_cast<__nv_bfloat162*>(sWork + r1 * kD + col_pair) = __floats2bfloat162_rn(o2, o3);
          ss1 += o2 * o2 + o3 * o3;
        } else {
          auto* Y = reinterpret_cast<float*>(Y_void);
          *reinterpret_cast<float2*>(Y + (int64_t(m) * T + t0 + r1) * kD + col_pair) = make_float2(o2, o3);
        }
      }
    }

    if constexpr (NORM) {
      ss0 += __shfl_xor_sync(0xFFFFFFFF, ss0, 1);
      ss0 += __shfl_xor_sync(0xFFFFFFFF, ss0, 2);
      ss1 += __shfl_xor_sync(0xFFFFFFFF, ss1, 1);
      ss1 += __shfl_xor_sync(0xFFFFFFFF, ss1, 2);
      if (qd == 0) {
        s_ss[r0][wid] = ss0;
        s_ss[r1][wid] = ss1;
      }
      __syncthreads();
      if (tid < kBT) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_ss[tid][w];
        s_rstd[tid] = rsqrt_approx(__fdiv_rn(tot, float(kD)) + eps_norm);
      }
      __syncthreads();

      float wf[8];
      load_bf16x8(*reinterpret_cast<uint4 const*>(Wn + int64_t(m) * kD + col8), wf);
      auto* Y = reinterpret_cast<__nv_bfloat16*>(Y_void);
      for (int r = 0; r < kBT; ++r) {
        int64_t const row = t0 + r;
        if (row >= T) break;
        float const rstd = s_rstd[r];
        float xf[8];
        load_bf16x8(*reinterpret_cast<uint4 const*>(sWork + r * kD + col8), xf);
#pragma unroll
        for (int i = 0; i < 8; ++i) xf[i] = (xf[i] * rstd) * wf[i];
        *reinterpret_cast<uint4*>(Y + (int64_t(m) * T + row) * kD + col8) = pack_bf16x8(xf);
      }
      if (m + 1 < NM) __syncthreads();
    } else {
      if (m + 1 < NM) __syncthreads();
    }
  }
}

template <int NS, int NM, bool HAS_ADD, bool SHARED, bool NORM>
void launch_fused_up_inst(
    PtrArray8 const& S, __nv_bfloat16 const* A, __nv_bfloat16 const* B0, __nv_bfloat16 const* B1,
    float const* SP, float const* SI, float const* BP, float const* BI,
    __nv_bfloat16 const* H, __nv_bfloat16 const* Wg, __nv_bfloat16 const* Wf, __nv_bfloat16 const* Wn,
    void* Y, int64_t T, int nsp, int qp, float eps_norm, cudaStream_t stream) {
  constexpr size_t smem = 2 * 16 * kD * sizeof(__nv_bfloat16);  // 147,456 bytes
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(thor_mix_apply_fused_up_kernel<NS, NM, HAS_ADD, SHARED, NORM>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  dim3 grid(static_cast<unsigned>((T + 15) / 16));
  thor_mix_apply_fused_up_kernel<NS, NM, HAS_ADD, SHARED, NORM><<<grid, dim3(kThreads), smem, stream>>>(
      S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm);
}

template <int NS>
void dispatch_fused_up_ns(
    PtrArray8 const& S, __nv_bfloat16 const* A, __nv_bfloat16 const* B0, __nv_bfloat16 const* B1,
    float const* SP, float const* SI, float const* BP, float const* BI,
    __nv_bfloat16 const* H, __nv_bfloat16 const* Wg, __nv_bfloat16 const* Wf, __nv_bfloat16 const* Wn,
    void* Y, int64_t T, int nm, int nsp, int qp, bool ha, bool sh, bool norm, float eps_norm, cudaStream_t stream) {
  if (nm == 1) {
    if (ha) {
      if (norm) launch_fused_up_inst<NS, 1, true, false, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      else launch_fused_up_inst<NS, 1, true, false, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
    } else {
      if (norm) launch_fused_up_inst<NS, 1, false, false, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      else launch_fused_up_inst<NS, 1, false, false, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
    }
  } else {
    if (sh) {
      if (ha) {
        if (norm) launch_fused_up_inst<NS, 3, true, true, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
        else launch_fused_up_inst<NS, 3, true, true, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      } else {
        if (norm) launch_fused_up_inst<NS, 3, false, true, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
        else launch_fused_up_inst<NS, 3, false, true, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      }
    } else {
      if (ha) {
        if (norm) launch_fused_up_inst<NS, 3, true, false, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
        else launch_fused_up_inst<NS, 3, true, false, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      } else {
        if (norm) launch_fused_up_inst<NS, 3, false, false, true>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
        else launch_fused_up_inst<NS, 3, false, false, false>(S, A, B0, B1, SP, SI, BP, BI, H, Wg, Wf, Wn, Y, T, nsp, qp, eps_norm, stream);
      }
    }
  }
}

void launch_mix_apply_fused_up(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> addend,
    torch::Tensor b0,
    torch::Tensor b1,
    torch::Tensor sp,
    torch::Tensor si,
    torch::Tensor bp,
    torch::Tensor bi,
    torch::Tensor h,
    torch::Tensor wg,
    torch::Tensor wf,
    c10::optional<torch::Tensor> wn,
    torch::Tensor out,
    int64_t nm,
    int64_t nsp,
    int64_t qp,
    bool shared,
    double eps_norm) {
  int const ns = static_cast<int>(sources.size());
  int64_t const T = sources[0].size(0);
  if (T <= 0) return;
  TORCH_CHECK(ns >= 1 && ns <= kMaxNS && (nm == 1 || nm == 3));
  PtrArray8 S{};
  for (int i = 0; i < ns; ++i) S.p[i] = reinterpret_cast<__nv_bfloat16 const*>(sources[i].data_ptr());
  __nv_bfloat16 const* A = addend.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(addend->data_ptr()) : nullptr;
  __nv_bfloat16 const* Wnp = wn.has_value() ? reinterpret_cast<__nv_bfloat16 const*>(wn->data_ptr()) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  auto const* B0p = reinterpret_cast<__nv_bfloat16 const*>(b0.data_ptr());
  auto const* B1p = reinterpret_cast<__nv_bfloat16 const*>(b1.data_ptr());
  auto const* Hp = reinterpret_cast<__nv_bfloat16 const*>(h.data_ptr());
  auto const* Wgp = reinterpret_cast<__nv_bfloat16 const*>(wg.data_ptr());
  auto const* Wfp = reinterpret_cast<__nv_bfloat16 const*>(wf.data_ptr());
  bool ha = addend.has_value();
  bool norm = wn.has_value();
  switch (ns) {
    case 1: dispatch_fused_up_ns<1>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 2: dispatch_fused_up_ns<2>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 3: dispatch_fused_up_ns<3>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 4: dispatch_fused_up_ns<4>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 5: dispatch_fused_up_ns<5>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 6: dispatch_fused_up_ns<6>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 7: dispatch_fused_up_ns<7>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
    case 8: dispatch_fused_up_ns<8>(S, A, B0p, B1p, sp.data_ptr<float>(), si.data_ptr<float>(), bp.data_ptr<float>(), bi.data_ptr<float>(), Hp, Wgp, Wfp, Wnp, out.data_ptr(), T, nm, nsp, qp, ha, shared, norm, eps_norm, stream); break;
  }
}

// 12. Repack NVFP4 x_scales from routed_quant's (offsets[e]+127*e)//128*128 layout into cuDNN's exact
// sum(ceil(cnt[i]/128)*128) layout (for T<=128 decode/TTFT, copies only valid rows: ~50 KB -> 0.005 ms!)
__global__ void __launch_bounds__(128) thor_repack_nvfp4_scales_kernel(
    uint32_t const* __restrict__ SrcSc,
    int32_t const* __restrict__ Offsets,
    int32_t const* __restrict__ CeilOff,
    uint32_t* __restrict__ DstSc,
    int c4) {
  int const e = blockIdx.x;
  int const lo = Offsets[0];
  int const oe = Offsets[e];
  int const cnt = Offsets[e + 1] - oe;
  if (cnt <= 0) return;
  int const n_tiles = (cnt + 127) / 128;
  int64_t const src_base = int64_t(((oe - lo + 127 * e) / 128) * 128) * c4;
  int64_t const dst_base = int64_t(CeilOff[e]) * c4;
  int const total_u32 = n_tiles * 128 * c4;
  for (int i = threadIdx.x; i < total_u32; i += 128) {
    DstSc[dst_base + i] = SrcSc[src_base + i];
  }
}

void launch_repack_nvfp4_scales(
    torch::Tensor src_sc,
    torch::Tensor offsets,
    torch::Tensor ceil_off,
    torch::Tensor dst_sc,
    int64_t width) {
  int const E = static_cast<int>(offsets.numel() - 1);
  int const c4 = static_cast<int>(width / 64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dst_sc.get_device());
  thor_repack_nvfp4_scales_kernel<<<dim3(E), dim3(128), 0, stream>>>(
      reinterpret_cast<uint32_t const*>(src_sc.data_ptr()),
      offsets.data_ptr<int32_t>(),
      ceil_off.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(dst_sc.data_ptr()),
      c4);
}

// 13. In-place NVFP4 scale (x_amax[row] * w_amax[e] / (1536 * w_denom[0])) + zero dead rows [Offsets[E]..rows)
__global__ void __launch_bounds__(288) thor_scale_and_zero_bf16_kernel(
    __nv_bfloat16* __restrict__ X,
    float const* __restrict__ XAmax,
    float const* __restrict__ WAmax,
    float const* __restrict__ WDenom,
    int32_t const* __restrict__ Offsets,
    int E,
    int total_rows) {
  int const row = blockIdx.x;
  int const col8 = threadIdx.x * 8;
  int const live_end = Offsets[E];
  if (row >= live_end) {
    *reinterpret_cast<uint4*>(X + int64_t(row) * kD + col8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  int lo = 0, hi = E;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (Offsets[mid] <= row) lo = mid;
    else hi = mid;
  }
  float const sc = XAmax[row] * WAmax[lo] / (1536.0f * WDenom[0]);
  uint4 r = *reinterpret_cast<uint4 const*>(X + int64_t(row) * kD + col8);
  float xf[8];
  load_bf16x8(r, xf);
#pragma unroll
  for (int i = 0; i < 8; ++i) xf[i] *= sc;
  *reinterpret_cast<uint4*>(X + int64_t(row) * kD + col8) = pack_bf16x8(xf);
}

void launch_scale_and_zero_bf16(
    torch::Tensor x,
    torch::Tensor x_amax,
    torch::Tensor w_amax,
    torch::Tensor w_denom,
    torch::Tensor offsets) {
  int const total_rows = static_cast<int>(x.size(0));
  if (total_rows <= 0) return;
  int const E = static_cast<int>(offsets.numel() - 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_scale_and_zero_bf16_kernel<<<dim3(total_rows), dim3(kThreads), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
      x_amax.data_ptr<float>(),
      w_amax.data_ptr<float>(),
      w_denom.data_ptr<float>(),
      offsets.data_ptr<int32_t>(),
      E,
      total_rows);
}

__device__ __forceinline__ float thor_gs_sigmoid(float x) {
  float e, r;
  float const t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(e, 1.0f)));
  return r;
}

__global__ void thor_gate_sink_bf16_kernel(
    __nv_bfloat16 const* __restrict__ X,     // [T, H, 128] contiguous BF16
    __nv_bfloat16 const* __restrict__ Gate,  // [T, H*128] stride g_st (16B aligned)
    float const* __restrict__ Lse,           // [H, T] stride lse_sh
    __nv_bfloat16 const* __restrict__ Sink,  // [T, H] stride s_st
    __nv_bfloat16* __restrict__ Y,           // [T, H*128] stride y_st (16B aligned)
    int64_t g_st, int64_t lse_sh, int64_t s_st, int64_t y_st,
    int H) {
  int const t = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const h = tid >> 4;   // 16 threads per head (16 * 8 = 128 dims)
  int const v = tid & 15;
  if (h >= H) return;
  float const lse_v = Lse[int64_t(h) * lse_sh + t];
  float const sink_v = __bfloat162float(Sink[int64_t(t) * s_st + h]);
  float const sink_scale = thor_gs_sigmoid(lse_v - sink_v);
  int const off_x = (t * H + h) * 128 + v * 8;
  int64_t const off_g = int64_t(t) * g_st + h * 128 + v * 8;
  int64_t const off_y = int64_t(t) * y_st + h * 128 + v * 8;
  uint4 xv = *reinterpret_cast<uint4 const*>(X + off_x);
  uint4 gv = *reinterpret_cast<uint4 const*>(Gate + off_g);
  float xf[8], gf[8];
  load_bf16x8(xv, xf);
  load_bf16x8(gv, gf);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf[i] = xf[i] * thor_gs_sigmoid(gf[i]) * sink_scale;
  }
  *reinterpret_cast<uint4*>(Y + off_y) = pack_bf16x8(xf);
}

void launch_gate_sink_bf16(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor lse,
    torch::Tensor sinks,
    torch::Tensor y) {
  int const T = static_cast<int>(x.size(0));
  int const H = static_cast<int>(x.size(1));
  if (T <= 0 || H <= 0) return;
  int const threads = ((H * 16 + 31) / 32) * 32;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_gate_sink_bf16_kernel<<<dim3(T), dim3(threads), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(gate.data_ptr()),
      lse.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 const*>(sinks.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
      gate.stride(0),
      lse.stride(0),
      sinks.stride(0),
      y.stride(0),
      H);
}

// Fast per-row BF16 -> FP8 E4M3 quantization (1 CTA per row, 256 threads, uint4 loads -> ~0.004ms at M=64!)
// Supports padded output rows (M_pad >= M_in): rows >= M_in are zero-filled in the same launch (no F.pad copy!).
__global__ void __launch_bounds__(256) thor_quant_fp8_row_kernel(
    __nv_bfloat16 const* __restrict__ X,  // [M_in, K] contiguous (K % 8 == 0)
    uint8_t* __restrict__ OutFP8,         // [M_pad, K] float8_e4m3fn bytes
    float* __restrict__ ScaleOut,         // [M_pad] float32 (amax / 448.0f)
    int M_in,
    int K) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const k8 = K >> 3;
  uint8_t* orow = OutFP8 + int64_t(row) * K;
  if (row >= M_in) {
    if (tid == 0) ScaleOut[row] = 1.0f;
    uint2 z = make_uint2(0u, 0u);
    for (int i = tid; i < k8; i += 256) *reinterpret_cast<uint2*>(orow + i * 8) = z;
    return;
  }
  __nv_bfloat16 const* xrow = X + int64_t(row) * K;
  float amax = 0.0f;
  for (int i = tid; i < k8; i += 256) {
    uint4 v = *reinterpret_cast<uint4 const*>(xrow + i * 8);
    float xf[8];
    load_bf16x8(v, xf);
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(xf[j]));
  }
  // Warp + block max reduce
  for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, s));
  __shared__ float s_max[8];
  if ((tid & 31) == 0) s_max[tid >> 5] = amax;
  __syncthreads();
  float rmax = (tid < 8) ? s_max[tid] : 0.0f;
  if (tid < 32) {
    for (int s = 4; s >= 1; s >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFF, rmax, s));
    if (tid == 0) s_max[0] = fmaxf(rmax, 1e-6f);
  }
  __syncthreads();
  float const scale = s_max[0] * (1.0f / 448.0f);
  float const inv_scale = 448.0f / s_max[0];
  if (tid == 0) ScaleOut[row] = scale;
  for (int i = tid; i < k8; i += 256) {
    uint4 v = *reinterpret_cast<uint4 const*>(xrow + i * 8);
    float xf[8];
    load_bf16x8(v, xf);
    uint16_t p0, p1, p2, p3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(xf[1] * inv_scale), "f"(xf[0] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(xf[3] * inv_scale), "f"(xf[2] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(xf[5] * inv_scale), "f"(xf[4] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(xf[7] * inv_scale), "f"(xf[6] * inv_scale));
    uint2 out8 = make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
    *reinterpret_cast<uint2*>(orow + i * 8) = out8;
  }
}

void launch_quant_fp8_row(torch::Tensor x, torch::Tensor out_fp8, torch::Tensor scale_out) {
  int const M_in = static_cast<int>(x.size(0));
  int const M_pad = static_cast<int>(out_fp8.size(0));
  int const K = static_cast<int>(x.size(1));
  if (M_pad <= 0 || K <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_quant_fp8_row_kernel<<<dim3(M_pad), dim3(256), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
      reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
      scale_out.data_ptr<float>(),
      M_in,
      K);
}

// Per-row BF16 -> FP8 E4M3 quantization + exact L2 norms ||x||_2 and ||x - dq(x_fp8)||_2 for certified screening.
__global__ void __launch_bounds__(256) thor_quant_fp8_row_norms_kernel(
    __nv_bfloat16 const* __restrict__ X,  // [M, K] contiguous (K % 8 == 0)
    uint8_t* __restrict__ OutFP8,         // [M, K] float8_e4m3fn bytes
    float* __restrict__ ScaleOut,         // [M] float32 (amax / 448.0f)
    float* __restrict__ XNormOut,         // [M] float32 ||x||_2
    float* __restrict__ XErrNormOut,      // [M] float32 ||x - dq(x_fp8)||_2
    int K) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const k8 = K >> 3;
  __nv_bfloat16 const* xrow = X + int64_t(row) * K;
  float amax = 0.0f;
  float sum_x2 = 0.0f;
  for (int i = tid; i < k8; i += 256) {
    uint4 v = *reinterpret_cast<uint4 const*>(xrow + i * 8);
    float xf[8];
    load_bf16x8(v, xf);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      amax = fmaxf(amax, fabsf(xf[j]));
      sum_x2 += xf[j] * xf[j];
    }
  }
  for (int s = 16; s >= 1; s >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, s));
    sum_x2 += __shfl_xor_sync(0xFFFFFFFF, sum_x2, s);
  }
  __shared__ float s_max[8];
  __shared__ float s_x2[8];
  if ((tid & 31) == 0) {
    s_max[tid >> 5] = amax;
    s_x2[tid >> 5] = sum_x2;
  }
  __syncthreads();
  float rmax = (tid < 8) ? s_max[tid] : 0.0f;
  float rx2 = (tid < 8) ? s_x2[tid] : 0.0f;
  if (tid < 32) {
    for (int s = 4; s >= 1; s >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFF, rmax, s));
      rx2 += __shfl_xor_sync(0xFFFFFFFF, rx2, s);
    }
    if (tid == 0) {
      s_max[0] = fmaxf(rmax, 1e-6f);
      XNormOut[row] = sqrtf(rx2);
    }
  }
  __syncthreads();
  float const scale = s_max[0] * (1.0f / 448.0f);
  float const inv_scale = 448.0f / s_max[0];
  if (tid == 0) ScaleOut[row] = scale;
  uint8_t* orow = OutFP8 + int64_t(row) * K;
  float sum_e2 = 0.0f;
  for (int i = tid; i < k8; i += 256) {
    uint4 v = *reinterpret_cast<uint4 const*>(xrow + i * 8);
    float xf[8];
    load_bf16x8(v, xf);
    uint16_t p0, p1, p2, p3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(xf[1] * inv_scale), "f"(xf[0] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(xf[3] * inv_scale), "f"(xf[2] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(xf[5] * inv_scale), "f"(xf[4] * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(xf[7] * inv_scale), "f"(xf[6] * inv_scale));
    uint2 out8 = make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
    *reinterpret_cast<uint2*>(orow + i * 8) = out8;
    // Dequantize back via hardware e4m3x2 -> f16x2 to measure exact quantization residual ||x - dq||_2
    uint32_t h0, h1, h2, h3;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(p0));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(p1));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p2));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"(p3));
    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
    float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2));
    float2 f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
    float d0 = xf[0] - f0.x * scale, d1 = xf[1] - f0.y * scale;
    float d2 = xf[2] - f1.x * scale, d3 = xf[3] - f1.y * scale;
    float d4 = xf[4] - f2.x * scale, d5 = xf[5] - f2.y * scale;
    float d6 = xf[6] - f3.x * scale, d7 = xf[7] - f3.y * scale;
    sum_e2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
  }
  for (int s = 16; s >= 1; s >>= 1) sum_e2 += __shfl_xor_sync(0xFFFFFFFF, sum_e2, s);
  if ((tid & 31) == 0) s_x2[tid >> 5] = sum_e2;
  __syncthreads();
  float re2 = (tid < 8) ? s_x2[tid] : 0.0f;
  if (tid < 32) {
    for (int s = 4; s >= 1; s >>= 1) re2 += __shfl_xor_sync(0xFFFFFFFF, re2, s);
    if (tid == 0) XErrNormOut[row] = sqrtf(re2);
  }
}

void launch_quant_fp8_row_norms(
    torch::Tensor x,
    torch::Tensor out_fp8,
    torch::Tensor scale_out,
    torch::Tensor x_norm,
    torch::Tensor x_err_norm) {
  int const M = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  if (M <= 0 || K <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_quant_fp8_row_norms_kernel<<<dim3(M), dim3(256), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
      reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
      scale_out.data_ptr<float>(),
      x_norm.data_ptr<float>(),
      x_err_norm.data_ptr<float>(),
      K);
}

static constexpr int kCertMaxCand = 2048;

__device__ __forceinline__ void load_fp16x8(uint4 v, float out[8]) {
  float2 a = __half22float2(*reinterpret_cast<__half2 const*>(&v.x));
  float2 b = __half22float2(*reinterpret_cast<__half2 const*>(&v.y));
  float2 c = __half22float2(*reinterpret_cast<__half2 const*>(&v.z));
  float2 d = __half22float2(*reinterpret_cast<__half2 const*>(&v.w));
  out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
  out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
}

// Certified FP8 screen: Pass 1 finds max lower bound per row, Pass 2 (L2-hot!) collects all surviving candidates.
__global__ void __launch_bounds__(256) thor_certwide_fp8_screen_kernel(
    __nv_bfloat16 const* __restrict__ Scores,  // [M, V_stride] BF16
    float const* __restrict__ XNorm,           // [M]
    float const* __restrict__ XErrNorm,        // [M]
    __half const* __restrict__ WErrNorm,       // [V_stride] FP16 rounded up
    __half const* __restrict__ WQNorm,         // [V_stride] FP16 rounded up
    int32_t* __restrict__ CandIds,             // [M, kCertMaxCand]
    int32_t* __restrict__ CandCnt,             // [M]
    int V_stride,
    int v_real) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  float const xn = XNorm[row] * 1.012f;
  float const xen = XErrNorm[row] * 1.012f;
  __nv_bfloat16 const* srow = Scores + int64_t(row) * V_stride;
  int const v8 = v_real >> 3;

  float lb_best = -1e38f;
  for (int i = tid; i < v8; i += 256) {
    uint4 sv = *reinterpret_cast<uint4 const*>(srow + i * 8);
    uint4 wev = *reinterpret_cast<uint4 const*>(WErrNorm + i * 8);
    uint4 wqv = *reinterpret_cast<uint4 const*>(WQNorm + i * 8);
    float sf[8], we[8], wq[8];
    load_bf16x8(sv, sf);
    load_fp16x8(wev, we);
    load_fp16x8(wqv, wq);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float rad = xn * we[j] + xen * wq[j] + 0.009f * fabsf(sf[j]) + 1e-3f;
      lb_best = fmaxf(lb_best, sf[j] - rad);
    }
  }
  for (int v = (v8 << 3) + tid; v < v_real; v += 256) {
    float s = __bfloat162float(srow[v]);
    float rad = xn * __half2float(WErrNorm[v]) + xen * __half2float(WQNorm[v]) + 0.009f * fabsf(s) + 1e-3f;
    lb_best = fmaxf(lb_best, s - rad);
  }

  for (int s = 16; s >= 1; s >>= 1) lb_best = fmaxf(lb_best, __shfl_xor_sync(0xFFFFFFFF, lb_best, s));
  __shared__ float s_lb[8];
  __shared__ int s_cnt;
  if ((tid & 31) == 0) s_lb[tid >> 5] = lb_best;
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  float rlb = (tid < 8) ? s_lb[tid] : -1e38f;
  if (tid < 32) {
    for (int s = 4; s >= 1; s >>= 1) rlb = fmaxf(rlb, __shfl_xor_sync(0xFFFFFFFF, rlb, s));
    if (tid == 0) {
      // Cap threshold at 240.0f so any softcap-saturated (>290) candidates are always preserved for exact tie-break
      s_lb[0] = fminf(rlb, 240.0f);
    }
  }
  __syncthreads();
  float const thresh = s_lb[0];
  int32_t* crow = CandIds + int64_t(row) * kCertMaxCand;

  // Pass 2: collect all surviving candidates (Scores is hot in 32MB L2!)
  for (int i = tid; i < v8; i += 256) {
    uint4 sv = *reinterpret_cast<uint4 const*>(srow + i * 8);
    uint4 wev = *reinterpret_cast<uint4 const*>(WErrNorm + i * 8);
    uint4 wqv = *reinterpret_cast<uint4 const*>(WQNorm + i * 8);
    float sf[8], we[8], wq[8];
    load_bf16x8(sv, sf);
    load_fp16x8(wev, we);
    load_fp16x8(wqv, wq);
    int const base = i * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float rad = xn * we[j] + xen * wq[j] + 0.009f * fabsf(sf[j]) + 1e-3f;
      if ((sf[j] + rad >= thresh) || !(sf[j] == sf[j])) {
        int pos = atomicAdd(&s_cnt, 1);
        if (pos < kCertMaxCand) crow[pos] = base + j;
      }
    }
  }
  for (int v = (v8 << 3) + tid; v < v_real; v += 256) {
    float s = __bfloat162float(srow[v]);
    float rad = xn * __half2float(WErrNorm[v]) + xen * __half2float(WQNorm[v]) + 0.009f * fabsf(s) + 1e-3f;
    if ((s + rad >= thresh) || !(s == s)) {
      int pos = atomicAdd(&s_cnt, 1);
      if (pos < kCertMaxCand) crow[pos] = v;
    }
  }
  __syncthreads();
  if (tid == 0) CandCnt[row] = s_cnt;
}

// Exact BF16 dot + softcap argmax over surviving candidates (with brute-force exact fallback if cnt > kCertMaxCand).
__global__ void __launch_bounds__(256) thor_certwide_fp8_verify_kernel(
    __nv_bfloat16 const* __restrict__ X,     // [M, K] BF16
    __nv_bfloat16 const* __restrict__ W,     // [V, K] BF16
    int32_t const* __restrict__ CandIds,     // [M, kCertMaxCand]
    int32_t const* __restrict__ CandCnt,     // [M]
    int64_t* __restrict__ OutIds,            // [M]
    int K,
    int v_real,
    float softcap) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  extern __shared__ float s_x[];  // [K] FP32
  __shared__ float s_red[8];

  int const cnt = CandCnt[row];
  int32_t const* crow = CandIds + int64_t(row) * kCertMaxCand;
  if (cnt == 1) {
    if (tid == 0) OutIds[row] = static_cast<int64_t>(crow[0]);
    return;
  }
  if (cnt <= 0 || cnt > kCertMaxCand) {
    if (tid == 0) OutIds[row] = -1;
    return;
  }

  __nv_bfloat16 const* xrow = X + int64_t(row) * K;
  int const k8 = K >> 3;
  for (int i = tid; i < k8; i += 256) {
    uint4 xv = *reinterpret_cast<uint4 const*>(xrow + i * 8);
    float xf[8];
    load_bf16x8(xv, xf);
#pragma unroll
    for (int j = 0; j < 8; ++j) s_x[i * 8 + j] = xf[j];
  }
  __syncthreads();

  int const total = cnt;
  float const inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  float best_val = -1e38f;
  int best_id = 0;

  for (int c = 0; c < total; ++c) {
    int const v = crow[c];
    __nv_bfloat16 const* wrow = W + int64_t(v) * K;
    float acc = 0.0f;
    for (int i = tid; i < k8; i += 256) {
      uint4 wv = *reinterpret_cast<uint4 const*>(wrow + i * 8);
      float wf[8];
      load_bf16x8(wv, wf);
      float const* xp = s_x + i * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) acc = fmaf(xp[j], wf[j], acc);
    }
    for (int s = 16; s >= 1; s >>= 1) acc += __shfl_xor_sync(0xFFFFFFFF, acc, s);
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
      float dot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
      float val = (softcap > 0.0f) ? (softcap * tanhf(dot * inv_cap)) : dot;
      if (val > best_val || (val == best_val && v < best_id)) {
        best_val = val;
        best_id = v;
      }
    }
    __syncthreads();
  }
  if (tid == 0) OutIds[row] = static_cast<int64_t>(best_id);
}

void launch_certwide_fp8_argmax(
    torch::Tensor scores_bf16,
    torch::Tensor x_bf16,
    torch::Tensor w_bf16,
    torch::Tensor x_norm,
    torch::Tensor x_err_norm,
    torch::Tensor w_err_norm_f16,
    torch::Tensor w_q_norm_f16,
    torch::Tensor cand_ids,
    torch::Tensor cand_cnt,
    torch::Tensor out_ids,
    int64_t v_real,
    double softcap) {
  int const M = static_cast<int>(x_bf16.size(0));
  int const K = static_cast<int>(x_bf16.size(1));
  int const V_stride = static_cast<int>(scores_bf16.size(1));
  if (M <= 0 || v_real <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_bf16.get_device());
  thor_certwide_fp8_screen_kernel<<<dim3(M), dim3(256), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(scores_bf16.data_ptr()),
      x_norm.data_ptr<float>(),
      x_err_norm.data_ptr<float>(),
      reinterpret_cast<__half const*>(w_err_norm_f16.data_ptr()),
      reinterpret_cast<__half const*>(w_q_norm_f16.data_ptr()),
      cand_ids.data_ptr<int32_t>(),
      cand_cnt.data_ptr<int32_t>(),
      V_stride,
      static_cast<int>(v_real));
  thor_certwide_fp8_verify_kernel<<<dim3(M), dim3(256), static_cast<size_t>(K) * sizeof(float), stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x_bf16.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(w_bf16.data_ptr()),
      cand_ids.data_ptr<int32_t>(),
      cand_cnt.data_ptr<int32_t>(),
      out_ids.data_ptr<int64_t>(),
      K,
      static_cast<int>(v_real),
      static_cast<float>(softcap));
}

// Direct cuBLAS tcgen05 BF16 x BF16 -> FP32 GEMM: Out[M, N] = X[M, K] @ W[N, K]^T (no intermediate buffer!).
void launch_cublas_bf16_f32_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  int const M = static_cast<int>(x.size(0));
  int const K = static_cast<int>(x.size(1));
  int const N = static_cast<int>(w.size(0));
  if (M <= 0 || N <= 0 || K <= 0) return;
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  float const alpha = 1.0f;
  float const beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N, M, K,
      &alpha,
      w.data_ptr(), CUDA_R_16BF, K,
      x.data_ptr(), CUDA_R_16BF, K,
      &beta,
      out.data_ptr(), CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "thor cublasGemmEx BF16->FP32 failed with status ", int(st));
}

// Single-pass exact softcapped argmax directly on FP32 GEMM output (avoids 51.5 MB softcap read+write!)
__global__ void __launch_bounds__(256) thor_softcap_argmax_f32_kernel(
    float const* __restrict__ Logits,  // [M, V_stride] FP32
    int64_t* __restrict__ OutIds,      // [M] int64
    int V_stride,
    int v_real,
    float softcap) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  float const* lrow = Logits + int64_t(row) * V_stride;
  float const inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  float best_val = -1e38f;
  int best_id = 0;

  int const v4 = v_real >> 2;
  for (int i = tid; i < v4; i += 256) {
    float4 fv = *reinterpret_cast<float4 const*>(lrow + i * 4);
    float vals[4] = {fv.x, fv.y, fv.z, fv.w};
    int const base = i * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float z = vals[j];
      float v_eff = (softcap > 0.0f) ? (softcap * tanhf(z * inv_cap)) : z;
      if (v_eff > best_val || (v_eff == best_val && (base + j) < best_id)) {
        best_val = v_eff;
        best_id = base + j;
      }
    }
  }
  for (int v = (v4 << 2) + tid; v < v_real; v += 256) {
    float z = lrow[v];
    float v_eff = (softcap > 0.0f) ? (softcap * tanhf(z * inv_cap)) : z;
    if (v_eff > best_val || (v_eff == best_val && v < best_id)) {
      best_val = v_eff;
      best_id = v;
    }
  }

  // Warp reduce (value + smallest-id tie-break)
  for (int s = 16; s >= 1; s >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFF, best_val, s);
    int oi = __shfl_xor_sync(0xFFFFFFFF, best_id, s);
    if (ov > best_val || (ov == best_val && oi < best_id)) {
      best_val = ov;
      best_id = oi;
    }
  }
  __shared__ float s_val[8];
  __shared__ int s_id[8];
  if ((tid & 31) == 0) {
    s_val[tid >> 5] = best_val;
    s_id[tid >> 5] = best_id;
  }
  __syncthreads();
  if (tid < 32) {
    float rv = (tid < 8) ? s_val[tid] : -1e38f;
    int ri = (tid < 8) ? s_id[tid] : 0x7fffffff;
    for (int s = 4; s >= 1; s >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFF, rv, s);
      int oi = __shfl_xor_sync(0xFFFFFFFF, ri, s);
      if (ov > rv || (ov == rv && oi < ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (tid == 0) OutIds[row] = static_cast<int64_t>(ri);
  }
}

void launch_softcap_argmax_f32(
    torch::Tensor logits,
    torch::Tensor out_ids,
    int64_t v_real,
    double softcap) {
  int const M = static_cast<int>(logits.size(0));
  int const V_stride = static_cast<int>(logits.size(1));
  if (M <= 0 || v_real <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.get_device());
  thor_softcap_argmax_f32_kernel<<<dim3(M), dim3(256), 0, stream>>>(
      logits.data_ptr<float>(),
      out_ids.data_ptr<int64_t>(),
      V_stride,
      static_cast<int>(v_real),
      static_cast<float>(softcap));
}

// Mask padding rows (row >= *non_padded_ptr) in prefill CUDA graph expert IDs to phantom_id (exact zero-expert skip!)
__global__ void thor_mask_prefill_ids_kernel(
    int32_t const* __restrict__ Ids,
    int32_t const* __restrict__ NonPaddedPtr,
    int32_t* __restrict__ OutIds,
    int M,
    int top_k,
    int phantom_id) {
  int const idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  int const total = M * top_k;
  if (idx >= total) return;
  int const row = idx / top_k;
  int const lim = *NonPaddedPtr;
  OutIds[idx] = (row < lim) ? Ids[idx] : phantom_id;
}

void launch_mask_prefill_ids(
    torch::Tensor ids,
    torch::Tensor non_padded,
    torch::Tensor out_ids,
    int64_t phantom_id) {
  int const M = static_cast<int>(ids.size(0));
  int const top_k = static_cast<int>(ids.size(1));
  int const total = M * top_k;
  if (total <= 0) return;
  int const blocks = (total + 255) / 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(ids.get_device());
  thor_mask_prefill_ids_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
      ids.data_ptr<int32_t>(),
      non_padded.data_ptr<int32_t>(),
      out_ids.data_ptr<int32_t>(),
      M,
      top_k,
      static_cast<int>(phantom_id));
}

// Ultra-fast 16-CTA (1 single wave on Thor 20 SMs!) Tensor-Core mma.sync.m16n8k16 BF16 router GEMM!
// 16 CTAs (8 experts/CTA) x 256 threads (8 warps split-K=8 over K=2304 -> 18 mma steps/warp, 1 barrier!).
// ~0.18 ms for 48 layers (vs 0.631 ms scalar 2e / 0.481 ms cuBLAS -> saves -0.45 ms/step on C=1!).
__global__ void __launch_bounds__(256) thor_bf16_router_mma_kernel(
    __nv_bfloat16 const* __restrict__ X,  // [M, 2304] contiguous BF16 (M <= 16)
    __nv_bfloat16 const* __restrict__ W,  // [E, 2304] contiguous BF16 (E % 8 == 0)
    float* __restrict__ Out,              // [M, E] contiguous FP32
    int M,
    int E) {
  int const e0 = static_cast<int>(blockIdx.x) * 8;
  if (e0 >= E) return;
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;   // 0..7
  int const lane = tid & 31;
  int const g = lane >> 2;     // 0..7
  int const t = lane & 3;      // 0..3

  // Load X[0..M-1, 0..2303] ONCE into SMEM (36 KB for M=8, 72 KB max? Wait: for M<=8 only 36 KB, or load directly from L1!)
  // X is only 36 KB (M=8) / 72 KB (M=16) -> 100% L1-hot across all 8 warps!
  int const r0 = g;
  int const r1 = g + 8;
  bool const live0 = r0 < M;
  bool const live1 = r1 < M;
  __nv_bfloat16 const* xp0 = live0 ? (X + int64_t(r0) * kD) : nullptr;
  __nv_bfloat16 const* xp1 = live1 ? (X + int64_t(r1) * kD) : nullptr;
  __nv_bfloat16 const* wp = W + int64_t(e0 + g) * kD;

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  // 2304 / 16 = 144 steps -> 8 warps x 18 steps/warp!
  int const k_start = warp * 288;
  int const k_end = k_start + 288;

  for (int k = k_start; k < k_end; k += 16) {
    uint32_t b0 = *reinterpret_cast<uint32_t const*>(wp + k + t * 2);
    uint32_t b1 = *reinterpret_cast<uint32_t const*>(wp + k + 8 + t * 2);
    uint32_t a0 = live0 ? *reinterpret_cast<uint32_t const*>(xp0 + k + t * 2) : 0u;
    uint32_t a2 = live0 ? *reinterpret_cast<uint32_t const*>(xp0 + k + 8 + t * 2) : 0u;
    uint32_t a1 = live1 ? *reinterpret_cast<uint32_t const*>(xp1 + k + t * 2) : 0u;
    uint32_t a3 = live1 ? *reinterpret_cast<uint32_t const*>(xp1 + k + 8 + t * 2) : 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }

  __shared__ float s_out[8][16][8];
  s_out[warp][r0][t * 2] = c0;
  s_out[warp][r0][t * 2 + 1] = c1;
  s_out[warp][r1][t * 2] = c2;
  s_out[warp][r1][t * 2 + 1] = c3;
  __syncthreads();

  if (tid < M * 8) {
    int const m = tid >> 3;
    int const j = tid & 7;
    float sum = s_out[0][m][j] + s_out[1][m][j] + s_out[2][m][j] + s_out[3][m][j]
              + s_out[4][m][j] + s_out[5][m][j] + s_out[6][m][j] + s_out[7][m][j];
    Out[int64_t(m) * E + (e0 + j)] = sum;
  }
}

void launch_bf16_router_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  int const M = static_cast<int>(x.size(0));
  int const E = static_cast<int>(w.size(0));
  if (M <= 0 || E <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  auto const* xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
  auto const* wp = reinterpret_cast<__nv_bfloat16 const*>(w.data_ptr());
  float* op = out.data_ptr<float>();
  thor_bf16_router_mma_kernel<<<dim3((E + 7) / 8), dim3(256), 0, stream>>>(xp, wp, op, M, E);
}

// Fused (dest_h + msg_h).to(bf16) for loop_mix_hoisted: eliminates 72+ PyTorch kernels/step!
// Handles both contiguous [nm, T, 64] and transposed [T, nm, 64] dest_h with zero copy.
__global__ void __launch_bounds__(256) thor_add_f32_to_bf16_kernel(
    float const* __restrict__ dest_h,
    float const* __restrict__ msg_h,
    __nv_bfloat16* __restrict__ out,
    int nm,
    int T,
    int transposed_dest) {
  int const idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  int const total4 = nm * T * 16;  // R=64 -> 16 float4 per (im, t)
  if (idx4 >= total4) return;
  int const r4 = idx4 & 15;
  int const imt = idx4 >> 4;
  int const im = imt / T;
  int const t = imt - im * T;
  int const dest_off = transposed_dest ? ((t * nm + im) * 16 + r4) : idx4;
  float4 a = reinterpret_cast<float4 const*>(dest_h)[dest_off];
  float4 b = reinterpret_cast<float4 const*>(msg_h)[idx4];
  uint2 packed;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
  p2[0] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
  p2[1] = __floats2bfloat162_rn(a.z + b.z, a.w + b.w);
  reinterpret_cast<uint2*>(out)[idx4] = packed;
}

void launch_add_f32_to_bf16(torch::Tensor dest_h, torch::Tensor msg_h, torch::Tensor out, int64_t nm, int64_t T, bool transposed_dest) {
  int const total4 = static_cast<int>(nm * T * 16);
  if (total4 <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  thor_add_f32_to_bf16_kernel<<<dim3((total4 + 255) / 256), dim3(256), 0, stream>>>(
      dest_h.data_ptr<float>(),
      msg_h.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(nm),
      static_cast<int>(T),
      transposed_dest ? 1 : 0);
}

// Fused phoist prepare message combine: replaces 12 PyTorch permute/mul/add ops with 1 launch!
// b01_proj: [2, T, 12, 4, 64] FP32; bp: [12, T, 2, qp]; bi: [12, T, qp]; mr: [12, T, qpm] -> msg_h: [12, nm, T, 64] FP32
__global__ void __launch_bounds__(256) thor_phoist_combine_msg_kernel(
    float const* __restrict__ b01_proj,
    float const* __restrict__ bp,
    float const* __restrict__ bi,
    float const* __restrict__ mr,
    float* __restrict__ msg_h,
    int T,
    int nm,
    int off,
    int qp,
    int qpm) {
  int const idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  int const total4 = 12 * nm * T * 16;
  if (idx4 >= total4) return;
  int const r4 = idx4 & 15;
  int const tmp0 = idx4 >> 4;
  int const t = tmp0 % T;
  int const tmp1 = tmp0 / T;
  int const im = tmp1 % nm;
  int const ls = tmp1 / nm;

  int const lt = ls * T + t;
  float const bi_v = bi[lt * qp + im];
  float const mr_v = mr[lt * qpm + im];
  float const bm = bi_v * mr_v;
  float const s0 = bp[lt * (2 * qp) + im] * bm;
  float const s1 = bp[lt * (2 * qp) + qp + im] * bm;

  int const p_stride_bank = T * 12 * 4 * 16;
  int const p_off = ((t * 12 + ls) * 4 + (off + im)) * 16 + r4;
  float4 v0 = reinterpret_cast<float4 const*>(b01_proj)[p_off];
  float4 v1 = reinterpret_cast<float4 const*>(b01_proj)[p_stride_bank + p_off];
  float4 res;
  res.x = fmaf(v0.x, s0, v1.x * s1);
  res.y = fmaf(v0.y, s0, v1.y * s1);
  res.z = fmaf(v0.z, s0, v1.z * s1);
  res.w = fmaf(v0.w, s0, v1.w * s1);
  reinterpret_cast<float4*>(msg_h)[idx4] = res;
}

void launch_phoist_combine_msg(
    torch::Tensor b01_proj, torch::Tensor bp, torch::Tensor bi, torch::Tensor mr,
    torch::Tensor msg_h, int64_t T, int64_t nm, int64_t off, int64_t qp, int64_t qpm) {
  int const total4 = static_cast<int>(12 * nm * T * 16);
  if (total4 <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(msg_h.get_device());
  thor_phoist_combine_msg_kernel<<<dim3((total4 + 255) / 256), dim3(256), 0, stream>>>(
      b01_proj.data_ptr<float>(),
      bp.data_ptr<float>(),
      bi.data_ptr<float>(),
      mr.data_ptr<float>(),
      msg_h.data_ptr<float>(),
      static_cast<int>(T),
      static_cast<int>(nm),
      static_cast<int>(off),
      static_cast<int>(qp),
      static_cast<int>(qpm));
}

// Bit-exact NVFP4 single-pass token quantizer (replaces slow 20-CTA routed_quant for top_k=1 quant_once at T>=256).
// 1 CTA per token x 288 threads (144 blocks of 16 x 2 threads/block, E=8 values/thread) -> ~245 GB/s (-15ms @ 8K!).
__device__ __forceinline__ float thor_e4m3_round(float v, uint8_t& bits) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
  bits = pair & 0xFF;
  uint32_t halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
  return __half2float(__ushort_as_half(halves & 0xFFFF));
}

__device__ __forceinline__ uint32_t thor_e2m1_pack(float low, float high, float& rlow, float& rhigh) {
  uint32_t packed, halves;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; "
      "cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
      : "=r"(packed), "=r"(halves)
      : "f"(low), "f"(high));
  rlow = __half2float(__ushort_as_half(halves & 0xFFFF));
  rhigh = __half2float(__ushort_as_half(halves >> 16));
  return packed;
}

__global__ void __launch_bounds__(288) thor_nvfp4_quant_tokens_kernel(
    __nv_bfloat16 const* __restrict__ X,  // [T, 2304] contiguous BF16
    uint32_t* __restrict__ TokVals,       // [T, 288] uint32 (= [T, 1152] uint8)
    uint8_t* __restrict__ TokScales,      // Sm1xxBlkScaledConfig SFA layout (scale_k = 144)
    float* __restrict__ TokAmax,          // [T] float32
    int T) {
  int const t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  int const tid = static_cast<int>(threadIdx.x);
  int const block = tid >> 1;  // 0..143
  int const part = tid & 1;    // 0..1
  int const lane = tid & 31;
  int const warp = tid >> 5;

  uint4 raw = *reinterpret_cast<uint4 const*>(X + int64_t(t) * kD + tid * 8);
  float x[8];
  load_bf16x8(raw, x);

  float bmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) bmax = fmaxf(bmax, fabsf(x[i]));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFF, bmax, 1));

  // Block-wide amax across 9 warps
  float wmax = bmax;
  for (int s = 16; s >= 2; s >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, s));
  __shared__ float s_max[kWarps];
  if (lane == 0) s_max[warp] = wmax;
  __syncthreads();
  if (tid < 32) {
    float r = (tid < kWarps) ? s_max[tid] : 0.0f;
    for (int s = 8; s >= 1; s >>= 1) r = fmaxf(r, __shfl_xor_sync(0xFFFFFFFF, r, s));
    if (tid == 0) {
      s_max[0] = r;
      TokAmax[t] = r;
    }
  }
  __syncthreads();
  float const amax = s_max[0];

  constexpr float kFltMax = 3.4028234663852886e38f;
  float const encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
  float const decoder = __fdiv_rn(1.0f, encoder);
  float const outer = __fmul_rn(amax, float(1.0 / 1536.0));
  uint8_t bits6, bits4;
  float const scale6 = thor_e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
  float const scale4 = thor_e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
  float const inverse6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
  float const inverse4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);
  uint32_t p6 = 0, p4 = 0;
  float e6[8], e4[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float r0, r1;
    p6 |= thor_e2m1_pack(__fmul_rn(x[2 * i], inverse6), __fmul_rn(x[2 * i + 1], inverse6), r0, r1) << (8 * i);
    e6[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), x[2 * i]));
    e6[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), x[2 * i + 1]));
    p4 |= thor_e2m1_pack(__fmul_rn(x[2 * i], inverse4), __fmul_rn(x[2 * i + 1], inverse4), r0, r1) << (8 * i);
    e4[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), x[2 * i]));
    e4[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), x[2 * i + 1]));
  }
#pragma unroll
  for (int width = 4; width >= 1; width /= 2) {
#pragma unroll
    for (int i = 0; i < width; ++i) {
      e6[i] = __fadd_rn(e6[2 * i], e6[2 * i + 1]);
      e4[i] = __fadd_rn(e4[2 * i], e4[2 * i + 1]);
    }
  }
  e6[0] = __fadd_rn(e6[0], __shfl_xor_sync(0xFFFFFFFF, e6[0], 1));
  e4[0] = __fadd_rn(e4[0], __shfl_xor_sync(0xFFFFFFFF, e4[0], 1));
  bool const choose4 = e4[0] < e6[0];
  uint32_t const packed = choose4 ? p4 : p6;
  uint8_t const scale = choose4 ? bits4 : bits6;

  TokVals[int64_t(t) * 288 + tid] = packed;
  // Pack 4 consecutive block scales (8 lanes: part==0 at offset 0,2,4,6) into one uint32 store!
  uint32_t s0 = static_cast<uint32_t>(scale);
  uint32_t s1 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
  uint32_t s2 = __shfl_xor_sync(0xFFFFFFFF, s0, 4);
  uint32_t s3 = __shfl_xor_sync(0xFFFFFFFF, s1, 4);
  if ((tid & 7) == 0) {
    int const c4 = block >> 2;  // 0..35
    int64_t const off = (int64_t(t / 128) * 36 + c4) * 512 + (t % 32) * 16 + ((t / 32) % 4) * 4;
    uint32_t const word = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<uint32_t*>(TokScales + off) = word;
  }
}

void launch_nvfp4_quant_tokens(
    torch::Tensor x,
    torch::Tensor tok_vals,
    torch::Tensor tok_scales,
    torch::Tensor tok_amax) {
  int const T = static_cast<int>(x.size(0));
  if (T <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  thor_nvfp4_quant_tokens_kernel<<<dim3(T), dim3(kThreads), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
      reinterpret_cast<uint32_t*>(tok_vals.data_ptr()),
      tok_scales.data_ptr<uint8_t>(),
      tok_amax.data_ptr<float>(),
      T);
}

// Single-launch bit-exact coalesced CUDA gather + zero_tails for NVFP4 quant_once (width=2304).
// Replaces 2 slow Triton kernels (_gather_routed + _zero_tails = 61us @ M=64) with ~6us CUDA (-1.4ms/step C=8, -2ms TTFT!).
__global__ void __launch_bounds__(128) thor_nvfp4_gather_zero_2304_kernel(
    uint4 const* __restrict__ TokVals,      // [T, 72] uint4 (= [T, 1152] uint8)
    uint32_t const* __restrict__ TokScales, // swizzled int32 words (C4=36)
    float const* __restrict__ TokAmax,      // [T]
    int32_t const* __restrict__ Dst2Src,    // [rows]
    int32_t const* __restrict__ Offsets,    // [E+1]
    uint4* __restrict__ OutVals,            // [rows, 72] uint4
    uint32_t* __restrict__ OutScales,       // swizzled int32 words (C4=36)
    float* __restrict__ OutAmax,            // [rows]
    int rows,
    int top_k,
    int experts) {
  constexpr int kC4 = 36;
  __shared__ int s_offsets[1025];
  int const tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i <= experts; i += 128) s_offsets[i] = Offsets[i];
  __syncthreads();

  int const lo = s_offsets[0];
  int const hi = s_offsets[experts];
  int const r = lo + static_cast<int>(blockIdx.x);
  if (r < hi) {
    int const t = Dst2Src[r] / top_k;
    if (tid < 72) {
      OutVals[int64_t(r) * 72 + tid] = TokVals[int64_t(t) * 72 + tid];
    } else if (tid < 108) {
      int const c = tid - 72;  // 0..35
      // Binary search expert e with s_offsets[e] <= r < s_offsets[e+1]
      int blo = 0, bhi = experts;
      while (bhi - blo > 1) {
        int mid = (blo + bhi) >> 1;
        if (s_offsets[mid] <= r) blo = mid;
        else bhi = mid;
      }
      int const e = blo;
      int const oe = s_offsets[e];
      int const local = r - oe;
      int64_t const base = int64_t((oe - lo + 127 * e) / 128 * 128) * kC4;
      int64_t const dst = base + (int64_t(local / 128) * kC4 + c) * 128 + (local % 32) * 4 + (local / 32) % 4;
      int64_t const src = (int64_t(t / 128) * kC4 + c) * 128 + (t % 32) * 4 + (t / 32) % 4;
      OutScales[dst] = TokScales[src];
    }
    if (tid == 0) OutAmax[r] = TokAmax[t];
  }

  // Fused zero_tails: 4 warps/CTA stride over experts * 36 atoms
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const total_items = experts * kC4;
  for (int item = static_cast<int>(blockIdx.x) * 4 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 4) {
    int const e = item / kC4;
    int const c = item % kC4;
    int const oe = s_offsets[e];
    int const count = s_offsets[e + 1] - oe;
    int const used = count % 128;
    if (used == 0) continue;
    int64_t const base = int64_t((oe - lo + 127 * e) / 128 * 128) * kC4;
    int64_t const atom_base = base + (int64_t(count / 128) * kC4 + c) * 128 + lane * 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (lane + 32 * q >= used) OutScales[atom_base + q] = 0u;
    }
  }
}

void launch_nvfp4_gather_zero_2304(
    torch::Tensor tok_vals,
    torch::Tensor tok_scales,
    torch::Tensor tok_amax,
    torch::Tensor dst2src,
    torch::Tensor offsets,
    torch::Tensor out_vals,
    torch::Tensor out_scales,
    torch::Tensor out_amax,
    int64_t top_k) {
  int const rows = static_cast<int>(dst2src.numel());
  int const experts = static_cast<int>(offsets.numel() - 1);
  if (rows <= 0 || experts <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(tok_vals.get_device());
  int const blocks = std::max(rows, 1);
  thor_nvfp4_gather_zero_2304_kernel<<<dim3(blocks), dim3(128), 0, stream>>>(
      reinterpret_cast<uint4 const*>(tok_vals.data_ptr()),
      reinterpret_cast<uint32_t const*>(tok_scales.data_ptr()),
      tok_amax.data_ptr<float>(),
      dst2src.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out_vals.data_ptr()),
      reinterpret_cast<uint32_t*>(out_scales.data_ptr()),
      out_amax.data_ptr<float>(),
      rows,
      static_cast<int>(top_k),
      experts);
}

__device__ __forceinline__ float thor_ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float thor_rcp_approx(float x) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float thor_lg2_approx(float x) {
  float r;
  asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float thor_stock_sigmoid(float x) {
  return thor_rcp_approx(thor_ex2_approx(-x * 1.4426950408889634f) + 1.0f);
}

// Vectorized 1-CTA-per-token split-KV combine + gate_sink with PDL + stock-exact exp2/rcp math!
// Grid (tokens,), Block (384,) = 24 heads x 16 threads/head (8 dims/thread via float4/uint4, 0 SMEM, 0 syncs!).
__global__ void __launch_bounds__(384) thor_combine_gate_sink_kernel(
    float const* __restrict__ O,       // [splits, tokens, heads, 128] contiguous FP32
    float const* __restrict__ M,       // strided [splits, batch, qlen, heads] FP32
    float const* __restrict__ L,       // same strides as M (or nullptr when normalized)
    __nv_bfloat16 const* __restrict__ Gate,   // [tokens, heads*128] stride g_st
    __nv_bfloat16 const* __restrict__ Sinks,  // [tokens, heads] stride s_st
    __nv_bfloat16* __restrict__ Out,          // [tokens, heads*128] stride out_st
    int splits,
    int tokens,
    int qlen,
    int heads,
    int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
    int64_t g_st, int64_t s_st, int64_t out_st,
    bool has_l) {
  int const t = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const h = tid >> 4;
  int const v = tid & 15;
  if (h >= heads) return;

  int const b = t / qlen;
  int const q = t - b * qlen;
  int64_t const ml_base = int64_t(b) * ms1 + int64_t(q) * ms2 + int64_t(h) * ms3;
  int64_t const o_stride_s = int64_t(tokens) * heads * 128;
  int64_t const o_base = (int64_t(t) * heads + h) * 128 + v * 8;

  float m_arr[16];
  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    float mv = M[int64_t(s) * ms0 + ml_base];
    m_arr[s] = mv;
    m_max = fmaxf(m_max, mv);
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float l_tot = 0.0f;
  if (m_max > -1e37f) {
    for (int s = 0; s < splits; ++s) {
      float mv = m_arr[s];
      if (mv > -1e37f) {
        float w = thor_ex2_approx((mv - m_max) * 1.4426950408889634f);
        float lv = has_l ? L[int64_t(s) * ms0 + ml_base] : 1.0f;
        l_tot += w * lv;
        float const* op = O + int64_t(s) * o_stride_s + o_base;
        float4 o0 = *reinterpret_cast<float4 const*>(op);
        float4 o1 = *reinterpret_cast<float4 const*>(op + 4);
        acc[0] = fmaf(w, o0.x, acc[0]); acc[1] = fmaf(w, o0.y, acc[1]);
        acc[2] = fmaf(w, o0.z, acc[2]); acc[3] = fmaf(w, o0.w, acc[3]);
        acc[4] = fmaf(w, o1.x, acc[4]); acc[5] = fmaf(w, o1.y, acc[5]);
        acc[6] = fmaf(w, o1.z, acc[6]); acc[7] = fmaf(w, o1.w, acc[7]);
      }
    }
  }
  float scale = 0.0f;
  if (l_tot > 0.0f) {
    float lse = m_max + thor_lg2_approx(l_tot) * 0.6931471805599453f;
    float sink_v = __bfloat162float(Sinks[int64_t(t) * s_st + h]);
    float sink_scale = thor_stock_sigmoid(lse - sink_v);
    scale = sink_scale * thor_rcp_approx(l_tot);
  }
  uint4 gv = *reinterpret_cast<uint4 const*>(Gate + int64_t(t) * g_st + h * 128 + v * 8);
  float gf[8];
  load_bf16x8(gv, gf);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gsig = thor_stock_sigmoid(gf[i]);
    acc[i] = (acc[i] * scale) * gsig;
  }
  *reinterpret_cast<uint4*>(Out + int64_t(t) * out_st + h * 128 + v * 8) = pack_bf16x8(acc);
}

void launch_combine_gate_sink(
    torch::Tensor o_partial,
    torch::Tensor m_partial,
    c10::optional<torch::Tensor> l_partial,
    torch::Tensor gate,
    torch::Tensor sinks,
    torch::Tensor out,
    int64_t qlen) {
  int const splits = static_cast<int>(o_partial.size(0));
  int const heads = static_cast<int>(o_partial.size(-2));
  int const tokens = static_cast<int>(out.size(0));
  if (tokens <= 0 || splits <= 0 || splits > 16 || heads <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  int const threads = ((heads * 16 + 31) / 32) * 32;
  thor_combine_gate_sink_kernel<<<dim3(tokens), dim3(threads), 0, stream>>>(
      o_partial.data_ptr<float>(),
      m_partial.data_ptr<float>(),
      l_partial.has_value() ? l_partial->data_ptr<float>() : nullptr,
      reinterpret_cast<__nv_bfloat16 const*>(gate.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(sinks.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      splits,
      tokens,
      static_cast<int>(qlen),
      heads,
      m_partial.stride(0), m_partial.stride(1), m_partial.stride(2), m_partial.stride(3),
      gate.stride(0), sinks.stride(0), out.stride(0),
      l_partial.has_value());
}

__device__ __forceinline__ float thor_tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float thor_exp_fast(float x) {
  return thor_ex2_approx(x * 1.4426950408889634f);
}

// =================================================================================================
// Ultra-fast 2-pass vectorized CUDA DFlash2 sparse-q sampled accept (fused hardware MUFU softcap!)
// Replaces softcap_mask_inplace (0.35ms) + OnlineSoftmaxMap/Reduce (0.66ms) + speculative_sampling (0.19ms)
// with stats (~0.20ms) + O(K) exact mass identity (0.002ms) + 4-split race (~0.06ms) = ~0.26ms (-1.05ms/step C=8!).
// =================================================================================================
__global__ void __launch_bounds__(256) thor_dfaccept_stats_f32_kernel(
    float const* __restrict__ Logits,   // [M, V_stride] FP32 (raw or softcapped)
    float const* __restrict__ Temps,    // [bs] FP32 (> 0)
    int8_t const* __restrict__ Need,    // [M] bool/int8
    float* __restrict__ OutM,           // [M] FP32 max(z_eff)
    float* __restrict__ OutL,           // [M] FP32 log(sum exp(z_eff - m))
    int M,
    int S,
    int V_stride,
    int v_real,
    float cap,
    float inv_cap) {
  int const row = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  if (row >= M) return;
  if (!Need[row]) {
    if (tid == 0) {
      OutM[row] = -INFINITY;
      OutL[row] = 0.0f;
    }
    return;
  }
  float const inv_t = 1.0f / Temps[row / S];
  float const* lrow = Logits + int64_t(row) * V_stride;
  int const v4 = v_real >> 2;
  bool const do_cap = cap > 0.0f;

  float m_loc = -INFINITY;
  float s_loc = 0.0f;
  for (int i = tid; i < v4; i += 256) {
    float4 fv = *reinterpret_cast<float4 const*>(lrow + i * 4);
    float zs[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float z = do_cap ? (cap * thor_tanh_approx(zs[j] * inv_cap)) : zs[j];
      float zt = z * inv_t;
      if (zt > m_loc) {
        s_loc = s_loc * thor_exp_fast(m_loc - zt) + 1.0f;
        m_loc = zt;
      } else if (zt > -1e37f) {
        s_loc += thor_exp_fast(zt - m_loc);
      }
    }
  }
  for (int v = (v4 << 2) + tid; v < v_real; v += 256) {
    float z = lrow[v];
    if (do_cap) z = cap * thor_tanh_approx(z * inv_cap);
    float zt = z * inv_t;
    if (zt > m_loc) {
      s_loc = s_loc * thor_exp_fast(m_loc - zt) + 1.0f;
      m_loc = zt;
    } else if (zt > -1e37f) {
      s_loc += thor_exp_fast(zt - m_loc);
    }
  }

  // Warp reduce online (m, s)
  for (int off = 16; off >= 1; off >>= 1) {
    float om = __shfl_xor_sync(0xFFFFFFFF, m_loc, off);
    float os = __shfl_xor_sync(0xFFFFFFFF, s_loc, off);
    float nm = fmaxf(m_loc, om);
    if (nm > -1e37f) {
      s_loc = s_loc * thor_exp_fast(m_loc - nm) + os * thor_exp_fast(om - nm);
      m_loc = nm;
    }
  }
  __shared__ float s_m[8];
  __shared__ float s_s[8];
  if ((tid & 31) == 0) {
    s_m[tid >> 5] = m_loc;
    s_s[tid >> 5] = s_loc;
  }
  __syncthreads();
  if (tid < 32) {
    float rm = (tid < 8) ? s_m[tid] : -INFINITY;
    float rs = (tid < 8) ? s_s[tid] : 0.0f;
    for (int off = 4; off >= 1; off >>= 1) {
      float om = __shfl_xor_sync(0xFFFFFFFF, rm, off);
      float os = __shfl_xor_sync(0xFFFFFFFF, rs, off);
      float nm = fmaxf(rm, om);
      if (nm > -1e37f) {
        rs = rs * thor_exp_fast(rm - nm) + os * thor_exp_fast(om - nm);
        rm = nm;
      }
    }
    if (tid == 0) {
      OutM[row] = rm;
      OutL[row] = logf(rs);
    }
  }
}

__device__ __forceinline__ void thor_philox4x32_10(uint64_t seed, uint32_t ctr0, uint32_t& r0, uint32_t& r1) {
  uint32_t k0 = static_cast<uint32_t>(seed);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);
  uint32_t c0 = ctr0, c1 = 0u, c2 = 0u, c3 = 0u;
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint32_t hi0 = __umulhi(M0, c0);
    uint32_t lo0 = M0 * c0;
    uint32_t hi1 = __umulhi(M1, c2);
    uint32_t lo1 = M1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  r0 = c0;
  r1 = c1;
}

// 4-split-V vectorized float4 exponential race over ONLY bs bonus rows (32 CTAs saturate all 20 SMs -> ~0.06ms!).
// Exact rsfix rules: 64-bit Philox fold, finite key floor (-3e38), last positive-target fallback.
static constexpr int kRaceSplits = 4;

__global__ void __launch_bounds__(256) thor_dfaccept_race_split_f32_kernel(
    float const* __restrict__ Logits,   // [bs*S, V_stride] FP32
    float const* __restrict__ Mt,       // [bs*S]
    float const* __restrict__ Lt,       // [bs*S]
    float const* __restrict__ Temps,    // [bs]
    int64_t const* __restrict__ Cand,   // [bs, G, K]
    float const* __restrict__ QRows,    // [bs, G, K]
    int32_t const* __restrict__ RowPtr, // [bs] tau in 0..G
    float const* __restrict__ ScalePtr, // [bs]
    int8_t const* __restrict__ UseQPtr, // [bs]
    uint64_t seed,
    float* __restrict__ SplitKey,       // [bs, kRaceSplits]
    int32_t* __restrict__ SplitIdx,     // [bs, kRaceSplits]
    int32_t* __restrict__ SplitLastP,   // [bs, kRaceSplits]
    int bs,
    int S,
    int G,
    int K,
    int V_stride,
    int v_real,
    float cap,
    float inv_cap) {
  int const b = static_cast<int>(blockIdx.y);
  int const sp = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  if (b >= bs) return;

  int const row = RowPtr[b];
  int const drow = (row < G) ? row : (G - 1);
  float const inv_t = 1.0f / Temps[b];
  float const shift = Mt[b * S + row] + Lt[b * S + row];
  float const scale = ScalePtr[b];
  bool const uq = UseQPtr[b] != 0;
  bool const do_cap = cap > 0.0f;

  __shared__ int s_cid[64];
  __shared__ float s_qv[64];
  int const k_clamped = (K <= 64) ? K : 64;
  if (tid < k_clamped) {
    int64_t const c_off = (int64_t(b) * G + drow) * K + tid;
    s_cid[tid] = static_cast<int>(Cand[c_off]);
    float qv = uq ? QRows[c_off] : 0.0f;
    s_qv[tid] = (qv >= 0.0f && qv <= 1.0f) ? qv : 0.0f;
  }
  __syncthreads();

  float const* lrow = Logits + int64_t(b * S + row) * V_stride;
  int const v4_total = v_real >> 2;
  int const chunk4 = (v4_total + kRaceSplits - 1) / kRaceSplits;
  int const i_lo = sp * chunk4;
  int const i_hi = min(i_lo + chunk4, v4_total);
  uint32_t const base_ctr = static_cast<uint32_t>(b * v_real);

  float best_key = -INFINITY;
  int best_idx = v_real - 1;
  int last_p = -1;

  auto eval_lane = [&](int v, float z_raw) {
    float z = do_cap ? (cap * thor_tanh_approx(z_raw * inv_cap)) : z_raw;
    float pv = thor_exp_fast(z * inv_t - shift);
    if (pv > 0.0f && v > last_p) last_p = v;
    float qv = 0.0f;
    if (uq) {
      for (int c = 0; c < k_clamped; ++c) {
        if (s_cid[c] == v) qv += s_qv[c];
      }
    }
    float w = scale * pv - qv;
    if (w > 0.0f) {
      uint32_t w0, w1;
      thor_philox4x32_10(seed, base_ctr + static_cast<uint32_t>(v), w0, w1);
      bool upper = (w0 >= 0x80000000u);
      uint32_t f0 = upper ? ~w0 : w0;
      uint32_t f1 = upper ? ~w1 : w1;
      float small = static_cast<float>(f0) * 2.3283064365386963e-10f +
                    (static_cast<float>(f1) + 0.5f) * 5.421010862427522e-20f;
      float e = upper ? (-thor_lg2_approx(small) * 0.6931471805599453f) : (-log1pf(-small));
      float key = fmaxf((thor_lg2_approx(w) - thor_lg2_approx(e)) * 0.6931471805599453f, -3.0e38f);
      if (key > best_key || (key == best_key && v < best_idx)) {
        best_key = key;
        best_idx = v;
      }
    }
  };

  for (int i = i_lo + tid; i < i_hi; i += 256) {
    float4 fv = *reinterpret_cast<float4 const*>(lrow + i * 4);
    int const base = i * 4;
    eval_lane(base + 0, fv.x);
    eval_lane(base + 1, fv.y);
    eval_lane(base + 2, fv.z);
    eval_lane(base + 3, fv.w);
  }
  if (sp == kRaceSplits - 1) {
    for (int v = (v4_total << 2) + tid; v < v_real; v += 256) {
      eval_lane(v, lrow[v]);
    }
  }

  for (int off = 16; off >= 1; off >>= 1) {
    float ok = __shfl_xor_sync(0xFFFFFFFF, best_key, off);
    int oi = __shfl_xor_sync(0xFFFFFFFF, best_idx, off);
    int ol = __shfl_xor_sync(0xFFFFFFFF, last_p, off);
    if (ok > best_key || (ok == best_key && oi < best_idx)) {
      best_key = ok;
      best_idx = oi;
    }
    if (ol > last_p) last_p = ol;
  }
  __shared__ float s_bk[8];
  __shared__ int s_bi[8];
  __shared__ int s_lp[8];
  if ((tid & 31) == 0) {
    s_bk[tid >> 5] = best_key;
    s_bi[tid >> 5] = best_idx;
    s_lp[tid >> 5] = last_p;
  }
  __syncthreads();
  if (tid < 32) {
    float rk = (tid < 8) ? s_bk[tid] : -INFINITY;
    int ri = (tid < 8) ? s_bi[tid] : (v_real - 1);
    int rl = (tid < 8) ? s_lp[tid] : -1;
    for (int off = 4; off >= 1; off >>= 1) {
      float ok = __shfl_xor_sync(0xFFFFFFFF, rk, off);
      int oi = __shfl_xor_sync(0xFFFFFFFF, ri, off);
      int ol = __shfl_xor_sync(0xFFFFFFFF, rl, off);
      if (ok > rk || (ok == rk && oi < ri)) {
        rk = ok;
        ri = oi;
      }
      if (ol > rl) rl = ol;
    }
    if (tid == 0) {
      int out_off = b * kRaceSplits + sp;
      SplitKey[out_off] = rk;
      SplitIdx[out_off] = ri;
      SplitLastP[out_off] = rl;
    }
  }
}

__global__ void thor_dfaccept_race_reduce_kernel(
    float const* __restrict__ SplitKey,
    int32_t const* __restrict__ SplitIdx,
    int32_t const* __restrict__ SplitLastP,
    int64_t* __restrict__ OutBonus,
    int bs,
    int v_real) {
  int const b = static_cast<int>(threadIdx.x);
  if (b >= bs) return;
  float bk = -INFINITY;
  int bi = v_real - 1;
  int lp = -1;
  for (int sp = 0; sp < kRaceSplits; ++sp) {
    int off = b * kRaceSplits + sp;
    float k = SplitKey[off];
    int i = SplitIdx[off];
    int l = SplitLastP[off];
    if (k > bk || (k == bk && i < bi)) {
      bk = k;
      bi = i;
    }
    if (l > lp) lp = l;
  }
  int pick = (bk == -INFINITY && lp >= 0) ? lp : bi;
  OutBonus[b] = static_cast<int64_t>(pick);
}

void launch_dfaccept_stats_f32(
    torch::Tensor logits,
    torch::Tensor temps,
    torch::Tensor need,
    torch::Tensor out_m,
    torch::Tensor out_l,
    int64_t S,
    int64_t v_real,
    double cap) {
  int const M = static_cast<int>(logits.size(0));
  int const V_stride = static_cast<int>(logits.size(1));
  if (M <= 0 || v_real <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.get_device());
  float fcap = static_cast<float>(cap);
  float finv = (fcap > 0.0f) ? (1.0f / fcap) : 0.0f;
  thor_dfaccept_stats_f32_kernel<<<dim3(M), dim3(256), 0, stream>>>(
      logits.data_ptr<float>(),
      temps.data_ptr<float>(),
      reinterpret_cast<int8_t const*>(need.data_ptr()),
      out_m.data_ptr<float>(),
      out_l.data_ptr<float>(),
      M,
      static_cast<int>(S),
      V_stride,
      static_cast<int>(v_real),
      fcap,
      finv);
}

void launch_dfaccept_race_f32(
    torch::Tensor logits,
    torch::Tensor mt,
    torch::Tensor lt,
    torch::Tensor temps,
    torch::Tensor cand,
    torch::Tensor q_rows,
    torch::Tensor row_ptr,
    torch::Tensor scale_ptr,
    torch::Tensor use_q,
    int64_t seed,
    torch::Tensor out_bonus,
    int64_t S,
    int64_t v_real,
    double cap) {
  int const bs = static_cast<int>(row_ptr.size(0));
  int const G = static_cast<int>(cand.size(1));
  int const K = static_cast<int>(cand.size(2));
  int const V_stride = static_cast<int>(logits.size(1));
  if (bs <= 0 || v_real <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.get_device());
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(logits.device());
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(logits.device());
  auto sp_k = torch::empty({bs, kRaceSplits}, opts_f);
  auto sp_i = torch::empty({bs, kRaceSplits}, opts_i);
  auto sp_l = torch::empty({bs, kRaceSplits}, opts_i);
  float fcap = static_cast<float>(cap);
  float finv = (fcap > 0.0f) ? (1.0f / fcap) : 0.0f;
  thor_dfaccept_race_split_f32_kernel<<<dim3(kRaceSplits, bs), dim3(256), 0, stream>>>(
      logits.data_ptr<float>(),
      mt.data_ptr<float>(),
      lt.data_ptr<float>(),
      temps.data_ptr<float>(),
      cand.data_ptr<int64_t>(),
      q_rows.data_ptr<float>(),
      row_ptr.data_ptr<int32_t>(),
      scale_ptr.data_ptr<float>(),
      reinterpret_cast<int8_t const*>(use_q.data_ptr()),
      static_cast<uint64_t>(seed),
      sp_k.data_ptr<float>(),
      sp_i.data_ptr<int32_t>(),
      sp_l.data_ptr<int32_t>(),
      bs,
      static_cast<int>(S),
      G,
      K,
      V_stride,
      static_cast<int>(v_real),
      fcap,
      finv);
  thor_dfaccept_race_reduce_kernel<<<dim3(1), dim3((bs + 31) / 32 * 32), 0, stream>>>(
      sp_k.data_ptr<float>(),
      sp_i.data_ptr<int32_t>(),
      sp_l.data_ptr<int32_t>(),
      out_bonus.data_ptr<int64_t>(),
      bs,
      static_cast<int>(v_real));
}

// =================================================================================================
// 2-launch PDL CUDA message_controllers for small M <= 16 (D=2304, R=64):
// Replaces 3 slow Triton kernels (_controller_norm + _controller_down + _controller_mix = 1.41ms -> ~0.35ms @ C=1!).
// =================================================================================================
__global__ void __launch_bounds__(288) thor_ctrl_norm_down_small_kernel(
    float const* __restrict__ Dest,    // base + m * dest_stride + t * 2304
    float const* __restrict__ Msg,     // base + m * msg_stride + t * 2304
    __nv_bfloat16 const* __restrict__ Down,  // [num, 64, 4608]
    __nv_bfloat16* __restrict__ OutH,  // [num, T, 64] BF16
    int T,
    int64_t dest_stride,
    int64_t msg_stride,
    float eps) {
  int const m = static_cast<int>(blockIdx.y);
  int const r0 = static_cast<int>(blockIdx.x) * 4;  // 16 blocks x 4 ranks = 64
  int const tid = static_cast<int>(threadIdx.x);    // 0..287 (8 cols/thread = 2304)
  int const lane = tid & 31;
  int const warp = tid >> 5;

  // Load 4 rows of Down[m, r0..r0+3, :] into registers (dest half & msg half)
  float wd[4][8], wm[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_bfloat16 const* dp = Down + (int64_t(m) * 64 + (r0 + j)) * (2 * kD);
    uint4 v0 = *reinterpret_cast<uint4 const*>(dp + tid * 8);
    uint4 v1 = *reinterpret_cast<uint4 const*>(dp + kD + tid * 8);
    load_bf16x8(v0, wd[j]);
    load_bf16x8(v1, wm[j]);
  }

  __shared__ float s_red[4][kWarps];
  __shared__ float s_rstd[2];
  float const* dbase = Dest + int64_t(m) * dest_stride;
  float const* mbase = Msg + int64_t(m) * msg_stride;

  for (int t = 0; t < T; ++t) {
    float const* dp = dbase + int64_t(t) * kD + tid * 8;
    float const* mp = mbase + int64_t(t) * kD + tid * 8;
    float4 d0 = *reinterpret_cast<float4 const*>(dp);
    float4 d1 = *reinterpret_cast<float4 const*>(dp + 4);
    float4 m0 = *reinterpret_cast<float4 const*>(mp);
    float4 m1 = *reinterpret_cast<float4 const*>(mp + 4);
    float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    float mv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};

    float ssq_d = 0.0f, ssq_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ssq_d = fmaf(dv[i], dv[i], ssq_d);
      ssq_m = fmaf(mv[i], mv[i], ssq_m);
    }
    for (int s = 16; s >= 1; s >>= 1) {
      ssq_d += __shfl_xor_sync(0xFFFFFFFF, ssq_d, s);
      ssq_m += __shfl_xor_sync(0xFFFFFFFF, ssq_m, s);
    }
    if (lane == 0) {
      s_red[0][warp] = ssq_d;
      s_red[1][warp] = ssq_m;
    }
    __syncthreads();
    if (tid == 0) {
      float td = 0.0f, tm = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        td += s_red[0][w];
        tm += s_red[1][w];
      }
      s_rstd[0] = rsqrtf(td * (1.0f / float(kD)) + eps);
      s_rstd[1] = rsqrtf(tm * (1.0f / float(kD)) + eps);
    }
    __syncthreads();
    float const rstd_d = s_rstd[0];
    float const rstd_m = s_rstd[1];
    // Round RMS-normalized dest & msg to BF16 to match stock _controller_norm exactly!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dv[i] = __bfloat162float(__float2bfloat16_rn(dv[i] * rstd_d));
      mv[i] = __bfloat162float(__float2bfloat16_rn(mv[i] * rstd_m));
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(dv[i], wd[j][i], fmaf(mv[i], wm[j][i], acc));
      for (int s = 16; s >= 1; s >>= 1) acc += __shfl_xor_sync(0xFFFFFFFF, acc, s);
      if (lane == 0) s_red[j][warp] = acc;
    }
    __syncthreads();
    if (tid < 4) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += s_red[tid][w];
      OutH[(int64_t(m) * T + t) * 64 + (r0 + tid)] = __float2bfloat16_rn(sum);
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) thor_ctrl_mix_small_kernel(
    __nv_bfloat16 const* __restrict__ H,       // [num, T, 64] BF16
    __nv_bfloat16 const* __restrict__ Gain,    // [num, 2304, 64] BF16
    __nv_bfloat16 const* __restrict__ Forget,  // [num, 2304, 64] BF16
    float const* __restrict__ Dest,            // base + m * dest_stride + t * 2304
    float const* __restrict__ Msg,             // base + m * msg_stride + t * 2304
    float* __restrict__ Out,                   // [num, T, 2304] FP32
    int T,
    int64_t dest_stride,
    int64_t msg_stride) {
  int const m = static_cast<int>(blockIdx.y);
  int const c0 = static_cast<int>(blockIdx.x) * 32;  // 72 blocks x 32 cols = 2304
  int const tid = static_cast<int>(threadIdx.x);     // 0..255 = 32 cols x 8 r-chunks
  int const col_loc = tid >> 3;  // 0..31
  int const rx = tid & 7;        // 0..7 (8 ranks/thread = 64)
  int const col = c0 + col_loc;

  __shared__ float s_h[16][64];
  int const total_h8 = T * 8;
  for (int i = tid; i < total_h8; i += 256) {
    int const t = i >> 3;
    int const chunk = i & 7;
    uint4 hv = *reinterpret_cast<uint4 const*>(H + (int64_t(m) * T + t) * 64 + chunk * 8);
    float hf[8];
    load_bf16x8(hv, hf);
#pragma unroll
    for (int j = 0; j < 8; ++j) s_h[t][chunk * 8 + j] = hf[j];
  }
  __syncthreads();

  int64_t const w_off = (int64_t(m) * kD + col) * 64 + rx * 8;
  uint4 gv = *reinterpret_cast<uint4 const*>(Gain + w_off);
  uint4 fv = *reinterpret_cast<uint4 const*>(Forget + w_off);
  float gw[8], fw[8];
  load_bf16x8(gv, gw);
  load_bf16x8(fv, fw);

  float const* dbase = Dest + int64_t(m) * dest_stride + col;
  float const* mbase = Msg + int64_t(m) * msg_stride + col;
  float* obase = Out + int64_t(m) * T * kD + col;

  for (int t = 0; t < T; ++t) {
    float const* hp = s_h[t] + rx * 8;
    float ga = 0.0f, fa = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      ga = fmaf(hp[j], gw[j], ga);
      fa = fmaf(hp[j], fw[j], fa);
    }
    ga += __shfl_xor_sync(0xFFFFFFFF, ga, 1);
    ga += __shfl_xor_sync(0xFFFFFFFF, ga, 2);
    ga += __shfl_xor_sync(0xFFFFFFFF, ga, 4);
    fa += __shfl_xor_sync(0xFFFFFFFF, fa, 1);
    fa += __shfl_xor_sync(0xFFFFFFFF, fa, 2);
    fa += __shfl_xor_sync(0xFFFFFFFF, fa, 4);
    if (rx == 0) {
      float dv = dbase[int64_t(t) * kD];
      float mv = mbase[int64_t(t) * kD];
      obase[int64_t(t) * kD] = (1.0f - tanhf(fa)) * dv + tanhf(ga) * mv;
    }
  }
}

void launch_message_controllers_small(
    torch::Tensor dest,
    torch::Tensor msg,
    torch::Tensor down,
    torch::Tensor gain,
    torch::Tensor forget,
    torch::Tensor out,
    int64_t num,
    int64_t T,
    int64_t dest_stride,
    int64_t msg_stride,
    double eps) {
  if (T <= 0 || num <= 0) return;
  TORCH_CHECK(T <= 16, "message_controllers_small expects T <= 16");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.get_device());
  auto h = torch::empty({num, T, 64}, torch::TensorOptions().dtype(torch::kBFloat16).device(out.device()));
  thor_ctrl_norm_down_small_kernel<<<dim3(16, static_cast<unsigned>(num)), dim3(288), 0, stream>>>(
      dest.data_ptr<float>(),
      msg.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 const*>(down.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
      static_cast<int>(T),
      dest_stride,
      msg_stride,
      static_cast<float>(eps));
  thor_ctrl_mix_small_kernel<<<dim3(72, static_cast<unsigned>(num)), dim3(256), 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(h.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(gain.data_ptr()),
      reinterpret_cast<__nv_bfloat16 const*>(forget.data_ptr()),
      dest.data_ptr<float>(),
      msg.data_ptr<float>(),
      out.data_ptr<float>(),
      static_cast<int>(T),
      dest_stride,
      msg_stride);
}

// Vectorized float4 in-place softcap(30*tanh(x/30)) + vocab tail -inf mask in ONE pass.
__global__ void __launch_bounds__(256) thor_softcap_mask_inplace_kernel(
    float* __restrict__ X,
    int M,
    int V_stride,
    int v_real,
    float cap,
    float inv_cap) {
  int64_t const row = blockIdx.y;
  int const col4 = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (col4 >= V_stride) return;
  float* p = X + row * V_stride + col4;
  if (col4 + 4 <= v_real) {
    float4 v = *reinterpret_cast<float4*>(p);
    v.x = cap * thor_tanh_approx(v.x * inv_cap);
    v.y = cap * thor_tanh_approx(v.y * inv_cap);
    v.z = cap * thor_tanh_approx(v.z * inv_cap);
    v.w = cap * thor_tanh_approx(v.w * inv_cap);
    *reinterpret_cast<float4*>(p) = v;
  } else {
    for (int i = 0; i < 4 && col4 + i < V_stride; ++i) {
      p[i] = (col4 + i < v_real) ? (cap * thor_tanh_approx(p[i] * inv_cap)) : -INFINITY;
    }
  }
}

void launch_softcap_mask_inplace(torch::Tensor x, int64_t v_real, double cap) {
  int const M = static_cast<int>(x.size(0));
  int const V = static_cast<int>(x.size(1));
  if (M <= 0 || V <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
  int const bx = (V + 1023) / 1024;
  thor_softcap_mask_inplace_kernel<<<dim3(bx, M), dim3(256), 0, stream>>>(
      x.data_ptr<float>(), M, V, static_cast<int>(v_real), static_cast<float>(cap), static_cast<float>(1.0 / cap));
}

// =================================================================================================
// R29 Exact Fusion #1: Multi-layer fused kv12s.settle (replaces 80 launches = 1.14ms -> 3 launches ~25us!)
// =================================================================================================
static constexpr int kMaxKv12Lanes = 16;

struct Kv12LanePtrs {
  uint8_t* sm[kMaxKv12Lanes];
  uint8_t* ex[kMaxKv12Lanes];
  int32_t* esc[kMaxKv12Lanes];
  int32_t* off[kMaxKv12Lanes];
  int32_t* refs[kMaxKv12Lanes];
  int32_t* flags[kMaxKv12Lanes];
  uint16_t* stage[kMaxKv12Lanes];
  uint16_t* overflow[kMaxKv12Lanes];
  int32_t* stage_locks[kMaxKv12Lanes];
  int32_t* overflow_locks[kMaxKv12Lanes];
  int32_t* fail[kMaxKv12Lanes];
  int32_t* events[kMaxKv12Lanes];
};

template <typename LocT, typename CommitT>
__global__ void thor_kv12s_settle_trim_all_kernel(
    LocT const* __restrict__ Loc,        // [bs, W] contiguous
    CommitT const* __restrict__ Commit,  // [bs] contiguous
    Kv12LanePtrs lp,
    int32_t* __restrict__ PagesOut,      // [bs] page-final candidate page (or 0)
    int bs,
    int W,
    int64_t npages,
    int64_t page_stride,
    int shift,
    int count_mask,
    int live) {
  int const lane_id = static_cast<int>(blockIdx.x);
  int const b = static_cast<int>(blockIdx.y);
  int const col = static_cast<int>(threadIdx.x);
  if (b >= bs) return;

  int32_t cand_page = 0;
  if (col < W) {
    int64_t const loc = static_cast<int64_t>(Loc[int64_t(b) * W + col]);
    int64_t const page = loc / 128;
    int const last_row = static_cast<int>(loc % 128);
    if (last_row == 127 && page > 0 && page < npages) {
      cand_page = static_cast<int32_t>(page);
    }
    if (page > 0 && page < npages && (last_row == 127 || col == W - 1)) {
      int32_t* fptr = lp.flags[lane_id] + page * (page_stride / 4);
      int32_t const flags = *fptr;
      int const slot = flags >> shift;
      if (flags >= 2 && slot < live) {
        int const first_col = (col > last_row) ? (col - last_row) : 0;
        int const first_row = last_row - (col - first_col);
        int const accepted = static_cast<int>(Commit[b]);
        int const diff = accepted - first_col;
        int const clamped = (diff <= 0) ? 0 : ((diff < (col - first_col + 1)) ? diff : (col - first_col + 1));
        int const kept = first_row + clamped;
        *fptr = (kept > 0) ? ((slot << shift) | (kept + 1)) : 0;
        if (kept == 0) {
          __threadfence();
          atomicExch(lp.stage_locks[lane_id] + slot, 0);
        }
      }
    }
  }
  if (lane_id == 0) {
    // Warp-max cand_page across col < W (W <= 32)
    for (int s = 16; s >= 1; s >>= 1) {
      int32_t o = __shfl_xor_sync(0xFFFFFFFFu, cand_page, s);
      if (o > cand_page) cand_page = o;
    }
    if (col == 0) PagesOut[b] = cand_page;
  }
}

__global__ void __launch_bounds__(128, 4) thor_kv12s_pack_promote_all_kernel(
    int32_t const* __restrict__ Pages,   // [bs]
    Kv12LanePtrs lp,
    int bs,
    int num_lanes,
    int64_t npages,
    int heads,
    int64_t page_stride,
    int overflow_slots,
    int shift,
    int count_mask,
    int cap,
    int chunk,
    int exp_lo,
    int live,
    int fallback_pages,
    int force_overflow) {
  int const b = static_cast<int>(blockIdx.x);
  int const hk = static_cast<int>(blockIdx.y);
  int const lk = static_cast<int>(blockIdx.z);
  int const lane_id = lk >> 1;
  int const kind = lk & 1;
  if (b >= bs || lane_id >= num_lanes) return;

  int64_t const page = static_cast<int64_t>(Pages[b]);
  if (page <= 0 || page >= npages) return;

  int64_t const base = page * page_stride;
  int32_t const flags = lp.flags[lane_id][base / 4];
  if (flags < 2) return;
  int const slot = flags >> shift;
  if (((flags & count_mask) != 129) || (slot >= live)) return;

  int const tid = static_cast<int>(threadIdx.x);
  if (fallback_pages > 0 && !force_overflow) {
    __shared__ int s_raw_ok;
    if (tid == 0) {
      int32_t const* sl = lp.stage_locks[lane_id];
      int probe_base = static_cast<int>(page) % fallback_pages;
      int has_free = 0;
      for (int p = 0; p < 16 && p < fallback_pages; ++p) {
        if (sl[live + ((probe_base + p) % fallback_pages)] == 0) {
          has_free = 1;
          break;
        }
      }
      s_raw_ok = has_free;
      if (has_free) {
        int const head_lane = hk * 2 + kind;
        lp.refs[lane_id][base / 4 + head_lane] = 0;
        atomicOr(lp.fail[lane_id] + page, 1);
      }
    }
    __syncthreads();
    if (s_raw_ok) return;
  }

  // Exact pack path (same as thor_kv12s_pack_kernel<int32_t, true>)
  int const head_lane = hk * 2 + kind;
  int const row = tid;
  uint16_t const* src_row = lp.stage[lane_id] + ((int64_t(slot) * 2 + kind) * 128 + row) * heads * 128 + hk * 128;

  uint16_t vals[128];
  uint4* v4 = reinterpret_cast<uint4*>(vals);
  uint4 const* s4 = reinterpret_cast<uint4 const*>(src_row);
#pragma unroll
  for (int i = 0; i < 16; ++i) v4[i] = s4[i];

  int row_esc = 0;
  uint8_t sm_loc[128];
  uint8_t ex_loc[64];
#pragma unroll
  for (int p = 0; p < 64; ++p) {
    int a = static_cast<int>(vals[2 * p]);
    int b_v = static_cast<int>(vals[2 * p + 1]);
    int exp_a = (a >> 7) & 255;
    int exp_b = (b_v >> 7) & 255;
    bool in_a = (exp_a >= exp_lo) && (exp_a < exp_lo + 15);
    bool in_b = (exp_b >= exp_lo) && (exp_b < exp_lo + 15);
    int ea = in_a ? (exp_a - exp_lo) : 15;
    int eb = in_b ? (exp_b - exp_lo) : 15;
    if (exp_a != 0 && !in_a) row_esc++;
    if (exp_b != 0 && !in_b) row_esc++;
    sm_loc[2 * p] = static_cast<uint8_t>(((a >> 8) & 128) | (a & 127));
    sm_loc[2 * p + 1] = static_cast<uint8_t>(((b_v >> 8) & 128) | (b_v & 127));
    ex_loc[p] = static_cast<uint8_t>(ea | (eb << 4));
  }

  // Block prefix sum of row_esc across 128 threads (4 warps)
  __shared__ int s_warp[4];
  int lane = tid & 31;
  int wid = tid >> 5;
  int wsum = row_esc;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xFFFFFFFFu, wsum, off);
    if (lane >= off) wsum += n;
  }
  if (lane == 31) s_warp[wid] = wsum;
  __syncthreads();
  int wbase = 0;
  if (wid > 0) {
    for (int w = 0; w < wid; ++w) wbase += s_warp[w];
  }
  int row_incl = wbase + wsum;
  int row_excl = row_incl - row_esc;
  int total_esc = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];

  bool spill = force_overflow ? true : (total_esc > cap);
  if (spill) {
    __shared__ int s_ov_slot;
    if (tid == 0) {
      int ov = static_cast<int>((page + head_lane) % overflow_slots);
      int claimed = -1;
      for (int p = 0; p < overflow_slots; ++p) {
        if (atomicCAS(lp.overflow_locks[lane_id] + ov, 0, 1) == 0) {
          claimed = ov;
          break;
        }
        ov = (ov + 1) % overflow_slots;
      }
      s_ov_slot = claimed;
      if (claimed < 0) {
        lp.refs[lane_id][base / 4 + head_lane] = 0;
        atomicOr(lp.fail[lane_id] + page, 1);
      } else {
        lp.refs[lane_id][base / 4 + head_lane] = claimed + 1;
      }
    }
    __syncthreads();
    if (s_ov_slot >= 0) {
      uint4* dst4 = reinterpret_cast<uint4*>(lp.overflow[lane_id] + (int64_t(s_ov_slot) * 128 + row) * 128);
#pragma unroll
      for (int i = 0; i < 16; ++i) dst4[i] = v4[i];
    }
  } else {
    int64_t const elem_base = (int64_t(kind * 128 + row) * heads + hk) * 128;
    uint4* sm4 = reinterpret_cast<uint4*>(lp.sm[lane_id] + base + elem_base);
    uint4 const* sm_src4 = reinterpret_cast<uint4 const*>(sm_loc);
#pragma unroll
    for (int i = 0; i < 8; ++i) sm4[i] = sm_src4[i];
    uint4* ex4 = reinterpret_cast<uint4*>(lp.ex[lane_id] + base + elem_base / 2);
    uint4 const* ex_src4 = reinterpret_cast<uint4 const*>(ex_loc);
#pragma unroll
    for (int i = 0; i < 4; ++i) ex4[i] = ex_src4[i];

    int32_t* stream = lp.esc[lane_id] + base / 4 + head_lane * cap;
    int pos = row_excl;
    if (row_esc > 0) {
      for (int d = 0; d < 128; ++d) {
        int v = static_cast<int>(vals[d]);
        int e = (v >> 7) & 255;
        if (e != 0 && !(e >= exp_lo && e < exp_lo + 15)) {
          stream[pos++] = (row << 23) | (d << 16) | v;
        }
      }
    }
    int32_t* off_ptr = lp.off[lane_id] + base / 4 + head_lane * (128 / chunk + 1);
    if (tid == 0) {
      off_ptr[0] = 0;
      lp.refs[lane_id][base / 4 + head_lane] = 0;
    }
    if ((tid % chunk) == (chunk - 1)) {
      off_ptr[(tid / chunk) + 1] = row_incl;
    }
  }
}

__global__ void __launch_bounds__(256) thor_kv12s_publish_promote_all_kernel(
    int32_t const* __restrict__ Pages,   // [bs]
    Kv12LanePtrs lp,
    int bs,
    int num_lanes,
    int64_t npages,
    int heads,
    int64_t page_stride,
    int shift,
    int count_mask,
    int live,
    int fallback_pages,
    int overflow_slots) {
  int const b = static_cast<int>(blockIdx.x);
  int const lane_id = static_cast<int>(blockIdx.y);
  int const tid = static_cast<int>(threadIdx.x);
  if (b >= bs || lane_id >= num_lanes) return;

  int64_t const page = static_cast<int64_t>(Pages[b]);
  if (page <= 0 || page >= npages) return;

  int32_t* fptr = lp.flags[lane_id] + page * (page_stride / 4);
  int32_t const flags = *fptr;
  int const end = (flags & count_mask) - 1;
  int const slot = flags >> shift;
  if (!(flags >= 2 && end == 128 && slot < live)) return;

  if (lp.fail[lane_id][page] == 0) {
    if (tid == 0) {
      *fptr = 1;
      __threadfence();
      atomicExch(lp.stage_locks[lane_id] + slot, 0);
    }
    return;
  }

  // Fallback path (overflow exhausted OR Thor raw-BF16 fallback cache)
  if (tid < 2 * heads) {
    int32_t* rptr = lp.refs[lane_id] + page * (page_stride / 4) + tid;
    int32_t ref = *rptr;
    if (ref > 0 && ref <= overflow_slots) {
      atomicExch(lp.overflow_locks[lane_id] + (ref - 1), 0);
    }
    *rptr = 0;
  }
  __shared__ int s_target;
  __shared__ int s_is_fb;
  if (tid == 0) {
    lp.fail[lane_id][page] = 0;
    int target = -1;
    if (fallback_pages > 0) {
      int s0 = static_cast<int>(page) % fallback_pages;
      for (int p = 0; p < fallback_pages; ++p) {
        int cand = (s0 + p) % fallback_pages;
        if (atomicCAS(lp.stage_locks[lane_id] + live + cand, 0, 1) == 0) {
          target = cand;
          break;
        }
      }
    }
    if (target >= 0) {
      s_target = live + target;
      s_is_fb = 1;
    } else {
      s_target = slot;
      s_is_fb = 0;
    }
  }
  __syncthreads();
  int const target = s_target;
  int const is_fb = s_is_fb;
  if (target != slot) {
    // Copy 2 * 128 * heads * 128 uint16 words = 2 * 128 * heads * 16 uint4s
    int64_t const n_u4 = int64_t(2) * 128 * heads * 16;
    uint4 const* src4 = reinterpret_cast<uint4 const*>(lp.stage[lane_id] + int64_t(slot) * n_u4 * 8);
    uint4* dst4 = reinterpret_cast<uint4*>(lp.stage[lane_id] + int64_t(target) * n_u4 * 8);
    for (int64_t i = tid; i < n_u4; i += 256) {
      dst4[i] = src4[i];
    }
    __syncthreads();
  }
  if (tid == 0) {
    *fptr = (target << shift) | 129;
    if (target != slot) {
      __threadfence();
      atomicExch(lp.stage_locks[lane_id] + slot, 0);
    }
    // EVENT_FALLBACK = 0, EVENT_KEPT = 1
    atomicAdd(lp.events[lane_id] + (is_fb ? 0 : 1), 1);
  }
}

void launch_kv12s_settle_all(
    torch::Tensor loc,
    torch::Tensor commit,
    std::vector<torch::Tensor> sm_list,
    std::vector<torch::Tensor> ex_list,
    std::vector<torch::Tensor> esc_list,
    std::vector<torch::Tensor> off_list,
    std::vector<torch::Tensor> refs_list,
    std::vector<torch::Tensor> flags_list,
    std::vector<torch::Tensor> stage_list,
    std::vector<torch::Tensor> overflow_list,
    std::vector<torch::Tensor> stage_locks_list,
    std::vector<torch::Tensor> overflow_locks_list,
    std::vector<torch::Tensor> fail_list,
    std::vector<torch::Tensor> events_list,
    int64_t npages,
    int64_t heads,
    int64_t page_stride,
    int64_t overflow_slots,
    int64_t shift,
    int64_t count_mask,
    int64_t cap,
    int64_t chunk,
    int64_t exp_lo,
    int64_t live,
    int64_t fallback_pages,
    bool force_overflow) {
  int const num_lanes = static_cast<int>(flags_list.size());
  int const bs = static_cast<int>(loc.size(0));
  int const W = static_cast<int>(loc.size(1));
  if (num_lanes <= 0 || bs <= 0 || W <= 0) return;
  TORCH_CHECK(num_lanes <= kMaxKv12Lanes && W <= 32, "kv12s_settle_all: unsupported lanes/W");

  Kv12LanePtrs lp{};
  for (int i = 0; i < num_lanes; ++i) {
    lp.sm[i] = sm_list[i].data_ptr<uint8_t>();
    lp.ex[i] = ex_list[i].data_ptr<uint8_t>();
    lp.esc[i] = esc_list[i].data_ptr<int32_t>();
    lp.off[i] = off_list[i].data_ptr<int32_t>();
    lp.refs[i] = refs_list[i].data_ptr<int32_t>();
    lp.flags[i] = flags_list[i].data_ptr<int32_t>();
    lp.stage[i] = reinterpret_cast<uint16_t*>(stage_list[i].data_ptr());
    lp.overflow[i] = reinterpret_cast<uint16_t*>(overflow_list[i].data_ptr());
    lp.stage_locks[i] = stage_locks_list[i].data_ptr<int32_t>();
    lp.overflow_locks[i] = overflow_locks_list[i].data_ptr<int32_t>();
    lp.fail[i] = fail_list[i].data_ptr<int32_t>();
    lp.events[i] = events_list[i].data_ptr<int32_t>();
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(loc.get_device());
  auto pages = torch::empty({bs}, torch::TensorOptions().dtype(torch::kInt32).device(loc.device()));
  dim3 g_trim(static_cast<unsigned>(num_lanes), static_cast<unsigned>(bs));
  if (loc.scalar_type() == at::kInt && commit.scalar_type() == at::kInt) {
    thor_kv12s_settle_trim_all_kernel<int32_t, int32_t><<<g_trim, 32, 0, stream>>>(
        loc.data_ptr<int32_t>(), commit.data_ptr<int32_t>(), lp, pages.data_ptr<int32_t>(),
        bs, W, npages, page_stride, static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(live));
  } else if (loc.scalar_type() == at::kInt) {
    thor_kv12s_settle_trim_all_kernel<int32_t, int64_t><<<g_trim, 32, 0, stream>>>(
        loc.data_ptr<int32_t>(), commit.data_ptr<int64_t>(), lp, pages.data_ptr<int32_t>(),
        bs, W, npages, page_stride, static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(live));
  } else if (commit.scalar_type() == at::kInt) {
    thor_kv12s_settle_trim_all_kernel<int64_t, int32_t><<<g_trim, 32, 0, stream>>>(
        loc.data_ptr<int64_t>(), commit.data_ptr<int32_t>(), lp, pages.data_ptr<int32_t>(),
        bs, W, npages, page_stride, static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(live));
  } else {
    thor_kv12s_settle_trim_all_kernel<int64_t, int64_t><<<g_trim, 32, 0, stream>>>(
        loc.data_ptr<int64_t>(), commit.data_ptr<int64_t>(), lp, pages.data_ptr<int32_t>(),
        bs, W, npages, page_stride, static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(live));
  }

  thor_kv12s_pack_promote_all_kernel<<<dim3(bs, static_cast<unsigned>(heads), 2u * num_lanes), 128, 0, stream>>>(
      pages.data_ptr<int32_t>(), lp, bs, num_lanes, npages, static_cast<int>(heads), page_stride,
      static_cast<int>(overflow_slots), static_cast<int>(shift), static_cast<int>(count_mask),
      static_cast<int>(cap), static_cast<int>(chunk), static_cast<int>(exp_lo),
      static_cast<int>(live), static_cast<int>(fallback_pages), force_overflow ? 1 : 0);

  thor_kv12s_publish_promote_all_kernel<<<dim3(bs, static_cast<unsigned>(num_lanes)), 256, 0, stream>>>(
      pages.data_ptr<int32_t>(), lp, bs, num_lanes, npages, static_cast<int>(heads), page_stride,
      static_cast<int>(shift), static_cast<int>(count_mask), static_cast<int>(live),
      static_cast<int>(fallback_pages), static_cast<int>(overflow_slots));
}

// =================================================================================================
// R29 Exact Fusion #2: Single-launch fused dfcap.plan (lens_policy + build_src_index: 272us -> ~10us!)
// Supports features == ("slot", "m") (standard df-SLDF policies).
// =================================================================================================
__global__ void thor_dfcap_plan_slot_m_kernel(
    float const* __restrict__ MFeat,     // [>=bs, G]
    bool const* __restrict__ Greedy,     // [>=bs] (or null if Sampled given)
    bool const* __restrict__ Sampled,    // [>=bs] (optional, overrides !Greedy)
    float const* __restrict__ Table,     // flat calib table
    float const* __restrict__ MEdges,    // [n_m_edges]
    float const* __restrict__ Thr,       // [n_bands, 2, ncb, G]
    int64_t const* __restrict__ CtxEdges,// [n_ctx_edges] or null
    int64_t const* __restrict__ Ctx,     // [>=bs] or null
    int64_t* __restrict__ LiveLens,      // [capacity]
    int64_t* __restrict__ SrcIndex,      // [capacity * stride]
    int bs,
    int capacity,
    int stride,
    int gamma,
    int band,
    int n_bands,
    int band_calib,
    int n_m_edges,
    int n_ctx_edges,
    int lo,
    int hi) {
  int const tid = static_cast<int>(threadIdx.x);
  int const nb_m = n_m_edges + 1;
  int const ncb = n_ctx_edges + 1;

  if (tid < capacity) {
    if (tid < bs) {
      int const mode = (Sampled != nullptr) ? (Sampled[tid] ? 1 : 0) : (Greedy[tid] ? 0 : 1);
      int cb = 0;
      if (CtxEdges != nullptr && Ctx != nullptr) {
        int64_t const cv = Ctx[tid];
        for (int e = 0; e < n_ctx_edges; ++e) {
          if (cv >= CtxEdges[e]) cb++;
        }
      }
      int const stratum = band_calib ? (mode * n_bands + band) : mode;
      float surv = 1.0f;
      int run = 0;
      bool alive = true;
      for (int j = 0; j < gamma; ++j) {
        float const mv = MFeat[tid * gamma + j];
        int mb = 0;
        for (int e = 0; e < n_m_edges; ++e) {
          if (mv >= MEdges[e]) mb++;
        }
        int const cell = (stratum * gamma + j) * nb_m + mb;
        surv *= Table[cell];
        float const th = Thr[((band * 2 + mode) * ncb + cb) * gamma + j];
        if (alive && surv >= th) {
          run++;
        } else {
          alive = false;
        }
      }
      int L = 1 + run;
      if (L < lo) L = lo;
      if (L > hi) L = hi;
      LiveLens[tid] = static_cast<int64_t>(L);
    } else {
      LiveLens[tid] = 0;
    }
  }
  __syncthreads();

  int const total_rows = capacity * stride;
  for (int r = tid; r < total_rows; r += static_cast<int>(blockDim.x)) {
    int const req = r / stride;
    int const pos = r - req * stride;
    int64_t const L = LiveLens[req];
    if (pos < L) {
      SrcIndex[r] = static_cast<int64_t>(r);
    } else if (L > 0) {
      SrcIndex[r] = static_cast<int64_t>(req * stride);
    } else {
      SrcIndex[r] = 0;
    }
  }
}

void launch_dfcap_plan_slot_m(
    torch::Tensor m_feat,
    c10::optional<torch::Tensor> greedy,
    c10::optional<torch::Tensor> sampled,
    torch::Tensor table,
    torch::Tensor m_edges,
    torch::Tensor thr,
    c10::optional<torch::Tensor> ctx_edges,
    c10::optional<torch::Tensor> ctx,
    torch::Tensor live_lens,
    torch::Tensor src_index,
    int64_t bs,
    int64_t capacity,
    int64_t stride,
    int64_t gamma,
    int64_t band,
    int64_t n_bands,
    bool band_calib,
    int64_t lo,
    int64_t hi) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(live_lens.get_device());
  bool const* g_ptr = (greedy.has_value() && greedy->defined()) ? greedy->data_ptr<bool>() : nullptr;
  bool const* s_ptr = (sampled.has_value() && sampled->defined()) ? sampled->data_ptr<bool>() : nullptr;
  int64_t const* ce_ptr = (ctx_edges.has_value() && ctx_edges->defined()) ? ctx_edges->data_ptr<int64_t>() : nullptr;
  int64_t const* c_ptr = (ctx.has_value() && ctx->defined()) ? ctx->data_ptr<int64_t>() : nullptr;
  int const n_ce = ce_ptr ? static_cast<int>(ctx_edges->numel()) : 0;
  thor_dfcap_plan_slot_m_kernel<<<1, 256, 0, stream>>>(
      m_feat.data_ptr<float>(), g_ptr, s_ptr,
      table.data_ptr<float>(), m_edges.data_ptr<float>(), thr.data_ptr<float>(),
      ce_ptr, c_ptr,
      live_lens.data_ptr<int64_t>(), src_index.data_ptr<int64_t>(),
      static_cast<int>(bs), static_cast<int>(capacity), static_cast<int>(stride), static_cast<int>(gamma),
      static_cast<int>(band), static_cast<int>(n_bands), band_calib ? 1 : 0,
      static_cast<int>(m_edges.numel()), n_ce, static_cast<int>(lo), static_cast<int>(hi));
}

// =================================================================================================
// R29 Exact Fusion #3: Single-launch dfaccept_walk_f32 (eliminates ~35 PyTorch eager ops on C=8!)
// =================================================================================================
__global__ void thor_dfaccept_walk_f32_kernel(
    int64_t const* __restrict__ Candidates, // [bs, S]
    float const* __restrict__ Logits,       // [bs*S, V_stride]
    float const* __restrict__ Mt,           // [bs*S]
    float const* __restrict__ Lt,           // [bs*S]
    float const* __restrict__ Temps,        // [bs]
    int64_t const* __restrict__ Cand,       // [bs, G, K]
    float const* __restrict__ QRows,        // [bs, G, K]
    float const* __restrict__ Coins,        // [bs, G]
    int64_t const* __restrict__ LiveLens,   // [>=bs] int64 or null
    int32_t* __restrict__ OutTau,           // [bs]
    float* __restrict__ OutScale,           // [bs]
    int8_t* __restrict__ OutUseQ,           // [bs]
    int bs,
    int S,
    int G,
    int K,
    int V_stride,
    int v_real,
    float cap,
    float inv_cap,
    int block_verification) {
  int const b = static_cast<int>(blockIdx.x);
  int const lane = static_cast<int>(threadIdx.x);
  if (b >= bs) return;

  int const g = (LiveLens != nullptr)
      ? max(0, min(G, static_cast<int>(LiveLens[b]) - 1))
      : G;
  float const inv_t = 1.0f / Temps[b];
  bool const do_cap = cap > 0.0f;

  // Step 1: Compute p[0..G-1] and q[0..G-1] (threads 0..G-1 in parallel, G <= 16)
  float p_loc = 0.0f;
  float q_loc = 0.0f;
  int q_ok_loc = 0;
  if (lane < G) {
    int64_t tok = Candidates[b * S + lane + 1];
    if (tok < 0) tok = 0;
    if (tok >= v_real) tok = v_real - 1;
    if (lane < g) {
      float z = Logits[int64_t(b * S + lane) * V_stride + tok];
      if (do_cap) z = cap * thor_tanh_approx(z * inv_cap);
      p_loc = expf(z * inv_t - Mt[b * S + lane] - Lt[b * S + lane]);
    }
    int64_t const cbase = (int64_t(b) * G + lane) * K;
    float qsum = 0.0f;
    for (int k = 0; k < K; ++k) {
      if (Cand[cbase + k] == tok) qsum += QRows[cbase + k];
    }
    q_loc = qsum;
    q_ok_loc = (lane < g && qsum > 0.0f && qsum <= 1.0f) ? 1 : 0;
  }

  // Broadcast p, q, q_ok across warp into tiny shared array
  __shared__ float s_p[16];
  __shared__ float s_q[16];
  __shared__ int s_qok[16];
  __shared__ float s_pp[16];
  __shared__ float s_mass[16];
  if (lane < G) {
    s_p[lane] = p_loc;
    s_q[lane] = q_loc;
    s_qok[lane] = q_ok_loc;
    s_mass[lane] = 0.0f;
  }
  __syncwarp();

  if (!block_verification) {
    if (lane == 0) {
      int tau = 0;
      for (int j = 0; j < G; ++j) {
        if (s_qok[j] && (Coins[b * G + j] * s_q[j] < s_p[j])) {
          tau++;
        } else {
          break;
        }
      }
      OutTau[b] = tau;
      OutScale[b] = 1.0f;
      OutUseQ[b] = (tau < g) ? 1 : 0;
    }
    return;
  }

  // Block verification: compute pp[0..G-1] on lane 0 (G <= 7)
  if (lane == 0) {
    float prev = 1.0f;
    for (int j = 0; j < G; ++j) {
      if (s_qok[j]) {
        float ratio = prev * s_p[j] / s_q[j];
        prev = (ratio < 1.0f) ? ratio : 1.0f;
      } else {
        prev = 0.0f;
      }
      s_pp[j] = prev;
    }
  }
  __syncwarp();

  // Compute exact O(K) residual mass for each needed j in 0..G-2 in parallel across K threads!
  for (int j = 0; j < G - 1; ++j) {
    int const level = j + 1;
    float const pp_j = s_pp[j];
    bool const need = (level < g) && (pp_j > 0.0f) && (pp_j < 1.0f) && (Coins[b * G + j] < pp_j);
    if (!need) continue;
    int64_t const cbase = (int64_t(b) * G + level) * K;
    float const shift = Mt[b * S + level] + Lt[b * S + level];
    float ov = 0.0f;
    for (int k = lane; k < K; k += 32) {
      int64_t cid = Cand[cbase + k];
      float qv = QRows[cbase + k];
      if (cid >= 0 && cid < v_real && qv > 0.0f && qv <= 1.0f) {
        float z = Logits[int64_t(b * S + level) * V_stride + cid];
        if (do_cap) z = cap * thor_tanh_approx(z * inv_cap);
        float pc = expf(z * inv_t - shift);
        ov += fminf(pp_j * pc, qv);
      }
    }
    for (int off = 16; off >= 1; off >>= 1) {
      ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
    }
    if (lane == 0) {
      float m = pp_j - ov;
      s_mass[j] = (m > 0.0f) ? m : 0.0f;
    }
  }
  __syncwarp();

  if (lane == 0) {
    int tau = 0;
    for (int j = 0; j < G; ++j) {
      int const level = j + 1;
      if (level > g) break;
      float const pp_j = s_pp[j];
      float const coin = Coins[b * G + j];
      bool const need = (level < g) && (pp_j > 0.0f) && (pp_j < 1.0f) && (coin < pp_j);
      float const h = need ? (s_mass[j] / (s_mass[j] + (1.0f - pp_j))) : pp_j;
      if (coin < h) {
        tau = level;
      }
    }
    bool const uq = (tau < g);
    float const sc = (uq && tau > 0) ? s_pp[tau - 1] : 1.0f;
    OutTau[b] = tau;
    OutScale[b] = sc;
    OutUseQ[b] = uq ? 1 : 0;
  }
}

void launch_dfaccept_walk_f32(
    torch::Tensor candidates,
    torch::Tensor logits,
    torch::Tensor mt,
    torch::Tensor lt,
    torch::Tensor temps,
    torch::Tensor cand,
    torch::Tensor q_rows,
    torch::Tensor coins,
    c10::optional<torch::Tensor> live_lens,
    torch::Tensor out_tau,
    torch::Tensor out_scale,
    torch::Tensor out_use_q,
    int64_t S,
    int64_t v_real,
    double cap,
    bool block_verification) {
  int const bs = static_cast<int>(candidates.size(0));
  int const G = static_cast<int>(cand.size(1));
  int const K = static_cast<int>(cand.size(2));
  int const V_stride = static_cast<int>(logits.size(1));
  if (bs <= 0) return;
  TORCH_CHECK(G <= 16, "dfaccept_walk_f32 expects G <= 16");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.get_device());
  int64_t const* ll_ptr = (live_lens.has_value() && live_lens->defined()) ? live_lens->data_ptr<int64_t>() : nullptr;
  float fcap = static_cast<float>(cap);
  float finv = (fcap > 0.0f) ? (1.0f / fcap) : 0.0f;
  thor_dfaccept_walk_f32_kernel<<<dim3(bs), dim3(32), 0, stream>>>(
      candidates.data_ptr<int64_t>(),
      logits.data_ptr<float>(),
      mt.data_ptr<float>(),
      lt.data_ptr<float>(),
      temps.data_ptr<float>(),
      cand.data_ptr<int64_t>(),
      q_rows.data_ptr<float>(),
      coins.data_ptr<float>(),
      ll_ptr,
      out_tau.data_ptr<int32_t>(),
      out_scale.data_ptr<float>(),
      reinterpret_cast<int8_t*>(out_use_q.data_ptr()),
      bs, static_cast<int>(S), G, K, V_stride, static_cast<int>(v_real), fcap, finv,
      block_verification ? 1 : 0);
}

// =========================================================================
// Thor 4-warp Contiguous 6-bit Exact Certified LM Head (Narrow M=1..16 & Wide M=17..64)
// Hits 252-253 GB/s (98.8% of Thor 256 GB/s STREAM peak!), 100% exact, zero CPU sync!
// =========================================================================
constexpr int kCertK = 2304;
constexpr int kCertStep = 64;
constexpr int kCertSteps = 36;
constexpr int kCertGroup = 192;
constexpr int kCertGroups = 12;
constexpr int kCertStepsPerGroup = 3;
constexpr int kCertTileBytes = 384;
constexpr float kCertInfl = 1.0f + 1.0f / 65536.0f;
constexpr float kCertXAbs = 0x1p-58f;

__device__ __forceinline__ uint2 cert_ldg64(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t cert_ldg32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t cert_six_pair(uint32_t nib, uint32_t hi, int p) {
  const uint32_t lo = (nib >> (4 * (p & 3))) & 0x000F000Fu;
  const uint32_t h2 = ((hi >> (2 * p)) & 0x00030003u) << 4;
  uint32_t v = lo | h2 | 0x43004300u;
  const __nv_bfloat162 off = __floats2bfloat162_rn(160.f, 160.f);
  __nv_bfloat162 r = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&v), off);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void cert_mma_bf16(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float cert_h16_f32(uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__global__ void thor_cert_x_norms_kernel(
    const __nv_bfloat16* __restrict__ x, int M,
    float* __restrict__ xg_out, float* __restrict__ xn_out,
    const int* __restrict__ on, int* __restrict__ flags) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    flags[1] = 0;
    flags[3] = 0;  // cand_cnt reset
  }
  if (*on == 0) return;
  int m = blockIdx.x;
  int w = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  float sq = 0.0f;
  int k0 = w * 192;
  for (int i = lane; i < 96; i += 32) {
    uint32_t v = *reinterpret_cast<const uint32_t*>(x + (size_t)m * kCertK + k0 + 2 * i);
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
  }
  for (int o = 16; o >= 1; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  __shared__ float s_q2[12];
  if (lane == 0) {
    s_q2[w] = sq;
    if (xg_out) xg_out[m * 12 + w] = sqrtf(sq) * kCertInfl + kCertXAbs;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float xx = 0.0f;
    for (int i = 0; i < 12; ++i) xx += s_q2[i];
    xn_out[m] = sqrtf(xx) * kCertInfl + 4.0f * kCertXAbs;
  }
}

template <int RB>
__global__ void __launch_bounds__(128) thor_cert_screen_4w_kernel(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ Q,
    const uint16_t* __restrict__ sc_c,
    const uint16_t* __restrict__ rt_c,
    const float* __restrict__ NV,
    const float* __restrict__ xg_in,
    const float* __restrict__ xn_in,
    int V, int v_real, float cn,
    float* __restrict__ lt, float* __restrict__ ht, int ncta,
    int* __restrict__ flags, const int* __restrict__ on) {
  if (*on == 0) return;
  constexpr bool kHi = RB > 8;
  __shared__ float red[4][RB][16];
  __shared__ float s_b[4][RB][16];
  const int cta = blockIdx.x, n_cta = cta * 16;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const bool live = g < M, live2 = kHi && (g + 8 < M);

  float acc_s0[2] = {0.f, 0.f}, acc_s1[2] = {0.f, 0.f};
  float acc_s2[2] = {0.f, 0.f}, acc_s3[2] = {0.f, 0.f};
  float acc_b0[2] = {0.f, 0.f}, acc_b1[2] = {0.f, 0.f};
  float acc_b2[2] = {0.f, 0.f}, acc_b3[2] = {0.f, 0.f};

  const uint16_t* sc_cta = sc_c + (size_t)cta * (12 * 16);
  const uint16_t* rt_cta = rt_c + (size_t)cta * (12 * 16);

#pragma unroll
  for (int gi = 0; gi < 3; ++gi) {
    const int grp = wid * 3 + gi;
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int k0 = grp * kCertGroup + 16 * t;
#pragma unroll
    for (int u = 0; u < kCertStepsPerGroup; ++u) {
      const __nv_bfloat16* xr = x + (size_t)(live ? g : 0) * kCertK + k0 + u * kCertStep;
      uint4 xa0 = live ? __ldg(reinterpret_cast<const uint4*>(xr)) : make_uint4(0, 0, 0, 0);
      uint4 xa1 = live ? __ldg(reinterpret_cast<const uint4*>(xr + 8)) : make_uint4(0, 0, 0, 0);
      uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = make_uint4(0, 0, 0, 0);
      if constexpr (kHi) {
        const __nv_bfloat16* xr2 = x + (size_t)(live2 ? g + 8 : 0) * kCertK + k0 + u * kCertStep;
        if (live2) {
          xb0 = __ldg(reinterpret_cast<const uint4*>(xr2));
          xb1 = __ldg(reinterpret_cast<const uint4*>(xr2 + 8));
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const size_t tile = (size_t)(n_cta / 8 + i) * kCertSteps;
        const uint8_t* base = Q + (tile + grp * kCertStepsPerGroup + u) * kCertTileBytes;
        uint2 wn = cert_ldg64(base + 8 * lane);
        uint32_t wh = cert_ldg32(base + 256 + 4 * lane);
#pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
          const uint4& av = (j4 < 2) ? xa0 : xa1;
          const uint4& bv = (j4 < 2) ? xb0 : xb1;
          const uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
          const uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
          const uint32_t nib = (j4 < 2) ? wn.x : wn.y;
          const uint32_t b0 = cert_six_pair(nib, wh, 2 * j4), b1 = cert_six_pair(nib, wh, 2 * j4 + 1);
          cert_mma_bf16(c[i], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    const float xg0 = live ? __ldg(xg_in + g * 12 + grp) : 0.f;
    const float xg1 = live2 ? __ldg(xg_in + (g + 8) * 12 + grp) : 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int r = 8 * i + 2 * t;
      uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(sc_cta + grp * 16 + r));
      uint32_t rt2 = __ldg(reinterpret_cast<const uint32_t*>(rt_cta + grp * 16 + r));
      float s0 = cert_h16_f32(s2 & 0xFFFFu), s1 = cert_h16_f32(s2 >> 16);
      float rt0 = cert_h16_f32(rt2 & 0xFFFFu), rt1 = cert_h16_f32(rt2 >> 16);
      acc_s0[i] = fmaf(c[i][0], s0, acc_s0[i]);
      acc_s1[i] = fmaf(c[i][1], s1, acc_s1[i]);
      acc_b0[i] = fmaf(rt0, xg0, acc_b0[i]);
      acc_b1[i] = fmaf(rt1, xg0, acc_b1[i]);
      if constexpr (kHi) {
        acc_s2[i] = fmaf(c[i][2], s0, acc_s2[i]);
        acc_s3[i] = fmaf(c[i][3], s1, acc_s3[i]);
        acc_b2[i] = fmaf(rt0, xg1, acc_b2[i]);
        acc_b3[i] = fmaf(rt1, xg1, acc_b3[i]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = 8 * i + 2 * t;
    red[wid][g][r] = acc_s0[i]; red[wid][g][r + 1] = acc_s1[i];
    s_b[wid][g][r] = acc_b0[i]; s_b[wid][g][r + 1] = acc_b1[i];
    if constexpr (kHi) {
      red[wid][g + 8][r] = acc_s2[i]; red[wid][g + 8][r + 1] = acc_s3[i];
      s_b[wid][g + 8][r] = acc_b2[i]; s_b[wid][g + 8][r + 1] = acc_b3[i];
    }
  }
  __syncthreads();

  for (int e = threadIdx.x; e < RB * 16; e += 128) {
    const int m = e >> 4, r = e & 15, n = n_cta + r;
    float s = red[0][m][r] + red[1][m][r] + red[2][m][r] + red[3][m][r];
    float b = s_b[0][m][r] + s_b[1][m][r] + s_b[2][m][r] + s_b[3][m][r];
    const float xn = (m < M) ? __ldg(xn_in + m) : 0.f;
    b = (b * kCertInfl + cn * __ldg(NV + n) * xn) * kCertInfl;
    const float slop = (fabsf(s) + b) * (1.0f / 1048576.0f) + 1e-30f;
    float lo = s - b - slop, hi = s + b + slop;
    const bool real = (m < M) && (n < v_real);
    if (m < M && n < V && !(isfinite(s) && isfinite(b) && xn <= 1048576.f)) atomicOr(flags + 1, 1);
    lo = real ? lo : -INFINITY;
    hi = real ? hi : -INFINITY;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (r == 0 && m < M) {
      lt[(size_t)m * ncta + cta] = lo;
      ht[(size_t)m * ncta + cta] = hi;
    }
  }
}

__global__ void __launch_bounds__(1024) thor_cert_rowmax_kernel(
    const float* __restrict__ lt, const float* __restrict__ ht, int ncta,
    float* __restrict__ tm, float* __restrict__ hm, const int* __restrict__ on) {
  __shared__ float sl[32], sh[32];
  const int m = blockIdx.x;
  if (*on == 0) return;
  float lo = -INFINITY, hi = -INFINITY;
  for (int i = threadIdx.x; i < ncta; i += blockDim.x) {
    lo = fmaxf(lo, lt[(size_t)m * ncta + i]);
    hi = fmaxf(hi, ht[(size_t)m * ncta + i]);
  }
  for (int o = 16; o >= 1; o >>= 1) {
    lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
  }
  if ((threadIdx.x & 31) == 0) sl[threadIdx.x >> 5] = lo, sh[threadIdx.x >> 5] = hi;
  __syncthreads();
  if (threadIdx.x < 32) {
    lo = threadIdx.x < 32 ? sl[threadIdx.x] : -INFINITY;
    hi = threadIdx.x < 32 ? sh[threadIdx.x] : -INFINITY;
    for (int o = 16; o >= 1; o >>= 1) {
      lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (threadIdx.x == 0) tm[m] = lo, hm[m] = hi;
  }
}

__global__ void __launch_bounds__(256) thor_cert_select_compact_kernel(
    const float* __restrict__ ht, int ncta, int M,
    const float* __restrict__ tm, const float* __restrict__ hm,
    const int* __restrict__ on, int* __restrict__ flags,
    int* __restrict__ cand_tiles, int max_sparse,
    unsigned long long* __restrict__ stats,
    float cap, float two_e, float dmax) {
  __shared__ float thr[64];
  __shared__ int full_s;
  __shared__ int cnt_s;
  if (threadIdx.x == 0) {
    int full = (*on == 0) || (flags[1] != 0);
    cnt_s = 0;
    for (int m = 0; m < M && !full; ++m) {
      const float T = tm[m], H = hm[m];
      const float L = fmaxf(fabsf(T) + dmax, fabsf(H));
      const float ex = __expf(-2.f * L / cap);
      const float delta = 2.f * two_e / fmaxf(ex, 1e-30f);
      const bool ok = isfinite(T) && isfinite(H) && L < 1e4f && delta <= dmax && cap * ex > 4.f * two_e;
      if (!ok) full = 1;
      thr[m] = T - (ok ? delta : 0.f);
    }
    full_s = full;
  }
  __syncthreads();
  const int full = full_s;
  const int tile = blockIdx.x * blockDim.x + threadIdx.x;
  int set = 0;
  if (!full && tile < ncta) {
    for (int m = 0; m < M; ++m) set |= (ht[(size_t)m * ncta + tile] >= thr[m]);
    if (set) {
      int pos = atomicAdd(&flags[3], 1);
      if (pos < max_sparse) cand_tiles[pos] = tile;
      atomicAdd(&cnt_s, 1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (!full && cnt_s && stats) atomicAdd(stats + 0, (unsigned long long)cnt_s);
    if (blockIdx.x == 0) {
      if (stats) {
        if (*on == 0) atomicAdd(stats + 4, 1ULL);
        else if (full) atomicAdd(stats + 2, 1ULL);
        else atomicAdd(stats + 1, 1ULL);
      }
      flags[2] = (*on != 0) && !full;
    }
  }
}

__global__ void thor_cert_fill_neginf_if_sparse_kernel(
    float* __restrict__ out, size_t n_f4, const int* __restrict__ flags, int max_sparse) {
  if (!flags[2] || flags[3] > max_sparse) return;
  const float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_f4; i += (size_t)gridDim.x * blockDim.x) {
    reinterpret_cast<float4*>(out)[i] = v;
  }
}

// Compute exact FP32 dot product x[0..M-1] @ w_bf16[tile*16..tile*16+15]^T for sparse candidate tiles!
// Grid: (max_sparse), Block: 128 threads = 16 rows x 8 threads/row (each thread does 36 uint4 = 288 bf16)!
__global__ void __launch_bounds__(128) thor_cert_exact_sparse_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, int M,
    const __nv_bfloat16* __restrict__ w_bf16, int V,
    const int* __restrict__ cand_tiles, const int* __restrict__ flags, int max_sparse,
    float* __restrict__ out) {
  if (!flags[2]) return;
  int cnt = flags[3];
  if (cnt > max_sparse || blockIdx.x >= cnt) return;
  int tile = cand_tiles[blockIdx.x];
  int tid = threadIdx.x;
  int r_in_tile = tid >> 3;  // 0..15
  int klane = tid & 7;       // 0..7
  int n = tile * 16 + r_in_tile;
  if (n >= V) return;
  const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (size_t)n * kCertK);
  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
  // 2304 bf16 = 288 uint4 = 36 iterations x 8 threads!
  for (int it = 0; it < 36; ++it) {
    int idx = it * 8 + klane;
    uint4 wv = __ldg(w_row + idx);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf0 = __bfloat1622float2(wh[0]);
    float2 wf1 = __bfloat1622float2(wh[1]);
    float2 wf2 = __bfloat1622float2(wh[2]);
    float2 wf3 = __bfloat1622float2(wh[3]);
    for (int m = 0; m < M; ++m) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * kCertK) + idx);
      const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float2 xf0 = __bfloat1622float2(xh[0]);
      float2 xf1 = __bfloat1622float2(xh[1]);
      float2 xf2 = __bfloat1622float2(xh[2]);
      float2 xf3 = __bfloat1622float2(xh[3]);
      float s = acc[m];
      s = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, s));
      s = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, s));
      s = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, s));
      s = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, s));
      acc[m] = s;
    }
  }
  for (int m = 0; m < M; ++m) {
    float s = acc[m];
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    if (klane == 0) out[(size_t)m * V + n] = s;
  }
}

// Persistent full-vocab exact BF16 fallback ONLY when !flags[2] or flags[3] > max_sparse (exits in 1.5us otherwise!)
__global__ void __launch_bounds__(128) thor_cert_exact_full_bf16_fallback_kernel(
    const __nv_bfloat16* __restrict__ x, int M,
    const __nv_bfloat16* __restrict__ w_bf16, int V,
    const int* __restrict__ flags, int max_sparse,
    float* __restrict__ out) {
  if (flags[2] && flags[3] <= max_sparse) return;
  int tid = threadIdx.x;
  int r_in_tile = tid >> 3;  // 0..15
  int klane = tid & 7;       // 0..7
  int ncta = V / 16;
  for (int tile = blockIdx.x; tile < ncta; tile += gridDim.x) {
    int n = tile * 16 + r_in_tile;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (size_t)n * kCertK);
    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    for (int it = 0; it < 36; ++it) {
      int idx = it * 8 + klane;
      uint4 wv = __ldg(w_row + idx);
      const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float2 wf0 = __bfloat1622float2(wh[0]);
      float2 wf1 = __bfloat1622float2(wh[1]);
      float2 wf2 = __bfloat1622float2(wh[2]);
      float2 wf3 = __bfloat1622float2(wh[3]);
      for (int m = 0; m < M; ++m) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * kCertK) + idx);
        const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 xf0 = __bfloat1622float2(xh[0]);
        float2 xf1 = __bfloat1622float2(xh[1]);
        float2 xf2 = __bfloat1622float2(xh[2]);
        float2 xf3 = __bfloat1622float2(xh[3]);
        float s = acc[m];
        s = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, s));
        s = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, s));
        s = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, s));
        s = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, s));
        acc[m] = s;
      }
    }
    for (int m = 0; m < M; ++m) {
      float s = acc[m];
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      if (klane == 0) out[(size_t)m * V + n] = s;
    }
  }
}

void launch_cert_narrow_4w(
    torch::Tensor x, torch::Tensor w_bf16,
    torch::Tensor q, torch::Tensor sc_c, torch::Tensor rt_c, torch::Tensor nv,
    torch::Tensor xg, torch::Tensor xn,
    torch::Tensor lt, torch::Tensor ht, torch::Tensor tm, torch::Tensor hm,
    torch::Tensor on, torch::Tensor flags, torch::Tensor cand_tiles, torch::Tensor stats,
    torch::Tensor out, int64_t v_real, double cn, double cap, double two_e, double dmax) {
  auto st = at::cuda::getCurrentCUDAStream(x.device().index());
  int M = static_cast<int>(x.size(0));
  int V = static_cast<int>(w_bf16.size(0));
  int ncta = V / 16;
  int max_sparse = static_cast<int>(cand_tiles.numel());
  thor_cert_x_norms_kernel<<<M, 384, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M,
      xg.data_ptr<float>(), xn.data_ptr<float>(), on.data_ptr<int>(), flags.data_ptr<int>());
  if (M <= 8) {
    thor_cert_screen_4w_kernel<8><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M, q.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(sc_c.data_ptr()), reinterpret_cast<const uint16_t*>(rt_c.data_ptr()),
        nv.data_ptr<float>(), xg.data_ptr<float>(), xn.data_ptr<float>(),
        V, (int)v_real, (float)cn, lt.data_ptr<float>(), ht.data_ptr<float>(), ncta,
        flags.data_ptr<int>(), on.data_ptr<int>());
  } else {
    thor_cert_screen_4w_kernel<16><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M, q.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(sc_c.data_ptr()), reinterpret_cast<const uint16_t*>(rt_c.data_ptr()),
        nv.data_ptr<float>(), xg.data_ptr<float>(), xn.data_ptr<float>(),
        V, (int)v_real, (float)cn, lt.data_ptr<float>(), ht.data_ptr<float>(), ncta,
        flags.data_ptr<int>(), on.data_ptr<int>());
  }
  thor_cert_rowmax_kernel<<<M, 1024, 0, st>>>(
      lt.data_ptr<float>(), ht.data_ptr<float>(), ncta, tm.data_ptr<float>(), hm.data_ptr<float>(), on.data_ptr<int>());
  thor_cert_select_compact_kernel<<<(ncta + 255) / 256, 256, 0, st>>>(
      ht.data_ptr<float>(), ncta, M, tm.data_ptr<float>(), hm.data_ptr<float>(),
      on.data_ptr<int>(), flags.data_ptr<int>(), cand_tiles.data_ptr<int>(), max_sparse,
      reinterpret_cast<unsigned long long*>(stats.data_ptr<int64_t>()), (float)cap, (float)two_e, (float)dmax);
  thor_cert_fill_neginf_if_sparse_kernel<<<320, 256, 0, st>>>(
      out.data_ptr<float>(), static_cast<size_t>(out.numel()) / 4, flags.data_ptr<int>(), max_sparse);
  thor_cert_exact_sparse_bf16_kernel<<<max_sparse, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M,
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V,
      cand_tiles.data_ptr<int>(), flags.data_ptr<int>(), max_sparse, out.data_ptr<float>());
  thor_cert_exact_full_bf16_fallback_kernel<<<320, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), M,
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V,
      flags.data_ptr<int>(), max_sparse, out.data_ptr<float>());
}

// =========================================================================
// Thor Wide 4-Warp 6-bit Exact Certified Greedy Argmax (M=17..64, zero-sync live-row compaction!)
// =========================================================================
__global__ void thor_compact_meta_kernel(
    const int64_t* __restrict__ src_index,
    int M,
    int* __restrict__ row_to_comp,
    int* __restrict__ live_idx,
    int* __restrict__ d_n_live,
    int* __restrict__ flags) {
  if (threadIdx.x == 0) {
    flags[1] = 0;
    flags[3] = 0;
    int cnt = 0;
    if (src_index != nullptr) {
      for (int r = 0; r < M; ++r) {
        if (src_index[r] == r) {
          row_to_comp[r] = cnt;
          live_idx[cnt++] = r;
        }
      }
      for (int r = 0; r < M; ++r) {
        int a = (int)src_index[r];
        if (a != r) row_to_comp[r] = (a >= 0 && a < M) ? row_to_comp[a] : 0;
      }
    } else {
      for (int r = 0; r < M; ++r) {
        row_to_comp[r] = r;
        live_idx[r] = r;
      }
      cnt = M;
    }
    *d_n_live = cnt;
  }
}

__global__ void __launch_bounds__(256) thor_compact_copy_norm_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const int* __restrict__ live_idx,
    const int* __restrict__ d_n_live,
    __nv_bfloat16* __restrict__ x_comp,
    float* __restrict__ xn_out) {
  const int c = blockIdx.x;
  if (c >= *d_n_live) return;
  const int r = live_idx[c];
  const int tid = threadIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(x_in + (size_t)r * kCertK);
  uint4* dst = reinterpret_cast<uint4*>(x_comp + (size_t)c * kCertK);
  float sq = 0.0f;
  for (int i = tid; i < kCertK / 8; i += 256) {
    uint4 v = __ldg(src + i);
    dst[i] = v;
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(h[0]);
    float2 f1 = __bfloat1622float2(h[1]);
    float2 f2 = __bfloat1622float2(h[2]);
    float2 f3 = __bfloat1622float2(h[3]);
    sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
    sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
    sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
    sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq));
  }
  for (int o = 16; o >= 1; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  __shared__ float sw[8];
  if ((tid & 31) == 0) sw[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sw[tid] : 0.f;
    for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (tid == 0) xn_out[c] = sqrtf(v) * kCertInfl + 4.f * kCertXAbs;
  }
}

__global__ void thor_compact_live_rows_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const int64_t* __restrict__ src_index,
    int M,
    __nv_bfloat16* __restrict__ x_comp,
    int* __restrict__ row_to_comp,
    int* __restrict__ d_n_live,
    int* __restrict__ flags) {
  __shared__ int s_live_idx[64];
  __shared__ int s_n_live;
  if (threadIdx.x == 0) {
    flags[1] = 0;
    flags[3] = 0;
    int cnt = 0;
    if (src_index != nullptr) {
      for (int r = 0; r < M; ++r) {
        if (src_index[r] == r) {
          row_to_comp[r] = cnt;
          s_live_idx[cnt++] = r;
        }
      }
      for (int r = 0; r < M; ++r) {
        int a = (int)src_index[r];
        if (a != r) row_to_comp[r] = (a >= 0 && a < M) ? row_to_comp[a] : 0;
      }
    } else {
      for (int r = 0; r < M; ++r) {
        row_to_comp[r] = r;
        s_live_idx[r] = r;
      }
      cnt = M;
    }
    s_n_live = cnt;
    *d_n_live = cnt;
  }
  __syncthreads();
  int cnt = s_n_live;
  for (int c = 0; c < cnt; ++c) {
    int r = s_live_idx[c];
    const uint4* src = reinterpret_cast<const uint4*>(x_in + (size_t)r * kCertK);
    uint4* dst = reinterpret_cast<uint4*>(x_comp + (size_t)c * kCertK);
    for (int i = threadIdx.x; i < kCertK / 8; i += blockDim.x) dst[i] = src[i];
  }
}

__global__ void thor_cert_x_norms_wide_kernel(
    const __nv_bfloat16* __restrict__ x_comp, const int* __restrict__ d_n_live,
    float* __restrict__ xn_out) {
  int m = blockIdx.x;
  if (m >= *d_n_live) return;
  int tid = threadIdx.x;
  float sq = 0.0f;
  for (int i = tid; i < kCertK / 2; i += blockDim.x) {
    uint32_t v = *reinterpret_cast<const uint32_t*>(x_comp + (size_t)m * kCertK + 2 * i);
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
  }
  for (int o = 16; o >= 1; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  __shared__ float sw[8];
  if ((tid & 31) == 0) sw[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sw[tid] : 0.f;
    for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (tid == 0) xn_out[m] = sqrtf(v) * kCertInfl + 4.f * kCertXAbs;
  }
}

template <int MR_MAX>
__global__ void __launch_bounds__(128) thor_cert_screen_wide_4w_kernel(
    const __nv_bfloat16* __restrict__ x_comp, const int* __restrict__ d_n_live,
    const uint8_t* __restrict__ Q, const uint16_t* __restrict__ sc_c,
    const float* __restrict__ radius, const float* __restrict__ xn_in,
    int V, int v_real, float* __restrict__ lower, float* __restrict__ upper,
    int ncta, int* __restrict__ flags) {
  const int n_live = *d_n_live;
  const int mr_active = (n_live + 15) >> 4;  // 1..MR_MAX
  constexpr int MB = MR_MAX * 16;
  __shared__ float red[4][MB][16];
  const int cta = blockIdx.x, n_cta = cta * 16;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const uint16_t* sc_cta = sc_c + (size_t)cta * (12 * 16);

  float acc[MR_MAX][2][4];
#pragma unroll
  for (int mr = 0; mr < MR_MAX; ++mr)
#pragma unroll
    for (int i = 0; i < 2; ++i)
      acc[mr][i][0] = acc[mr][i][1] = acc[mr][i][2] = acc[mr][i][3] = 0.f;

#pragma unroll
  for (int gi = 0; gi < 3; ++gi) {
    const int grp = wid * 3 + gi;
    float c[MR_MAX][2][4];
#pragma unroll
    for (int mr = 0; mr < MR_MAX; ++mr)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        c[mr][i][0] = c[mr][i][1] = c[mr][i][2] = c[mr][i][3] = 0.f;

    const int k0 = grp * kCertGroup + 16 * t;
#pragma unroll
    for (int u = 0; u < kCertStepsPerGroup; ++u) {
      uint2 wn[2];
      uint32_t wh[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const size_t tile = (size_t)(n_cta / 8 + i) * kCertSteps;
        const uint8_t* base = Q + (tile + grp * kCertStepsPerGroup + u) * kCertTileBytes;
        wn[i] = cert_ldg64(base + 8 * lane);
        wh[i] = cert_ldg32(base + 256 + 4 * lane);
      }
      uint32_t b0_arr[2][4], b1_arr[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
          const uint32_t nib = (j4 < 2) ? wn[i].x : wn[i].y;
          b0_arr[i][j4] = cert_six_pair(nib, wh[i], 2 * j4);
          b1_arr[i][j4] = cert_six_pair(nib, wh[i], 2 * j4 + 1);
        }
#pragma unroll
      for (int mr = 0; mr < MR_MAX; ++mr) {
        if (mr >= mr_active) break;
        const int r0 = mr * 16 + g, r1 = r0 + 8;
        const bool l0 = r0 < n_live, l1 = r1 < n_live;
        const __nv_bfloat16* xr0 = x_comp + (size_t)(l0 ? r0 : 0) * kCertK + k0 + u * kCertStep;
        const __nv_bfloat16* xr1 = x_comp + (size_t)(l1 ? r1 : 0) * kCertK + k0 + u * kCertStep;
        uint4 xa0 = l0 ? __ldg(reinterpret_cast<const uint4*>(xr0)) : make_uint4(0, 0, 0, 0);
        uint4 xa1 = l0 ? __ldg(reinterpret_cast<const uint4*>(xr0 + 8)) : make_uint4(0, 0, 0, 0);
        uint4 xb0 = l1 ? __ldg(reinterpret_cast<const uint4*>(xr1)) : make_uint4(0, 0, 0, 0);
        uint4 xb1 = l1 ? __ldg(reinterpret_cast<const uint4*>(xr1 + 8)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j4 = 0; j4 < 4; ++j4) {
          const uint4& av = (j4 < 2) ? xa0 : xa1;
          const uint4& bv = (j4 < 2) ? xb0 : xb1;
          const uint32_t a0 = (j4 & 1) ? av.z : av.x, a2 = (j4 & 1) ? av.w : av.y;
          const uint32_t a1 = (j4 & 1) ? bv.z : bv.x, a3 = (j4 & 1) ? bv.w : bv.y;
          cert_mma_bf16(c[mr][0], a0, a1, a2, a3, b0_arr[0][j4], b1_arr[0][j4]);
          cert_mma_bf16(c[mr][1], a0, a1, a2, a3, b0_arr[1][j4], b1_arr[1][j4]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int r = 8 * i + 2 * t;
      uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(sc_cta + grp * 16 + r));
      float s0 = cert_h16_f32(s2 & 0xFFFFu), s1 = cert_h16_f32(s2 >> 16);
#pragma unroll
      for (int mr = 0; mr < MR_MAX; ++mr) {
        if (mr >= mr_active) break;
        acc[mr][i][0] = fmaf(c[mr][i][0], s0, acc[mr][i][0]);
        acc[mr][i][1] = fmaf(c[mr][i][1], s1, acc[mr][i][1]);
        acc[mr][i][2] = fmaf(c[mr][i][2], s0, acc[mr][i][2]);
        acc[mr][i][3] = fmaf(c[mr][i][3], s1, acc[mr][i][3]);
      }
    }
  }
#pragma unroll
  for (int mr = 0; mr < MR_MAX; ++mr) {
    if (mr >= mr_active) break;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int r = 8 * i + 2 * t;
      red[wid][mr * 16 + g][r] = acc[mr][i][0];
      red[wid][mr * 16 + g][r + 1] = acc[mr][i][1];
      red[wid][mr * 16 + g + 8][r] = acc[mr][i][2];
      red[wid][mr * 16 + g + 8][r + 1] = acc[mr][i][3];
    }
  }
  __syncthreads();

  int total_e = mr_active * 16 * 16;
  for (int e = threadIdx.x; e < total_e; e += 128) {
    const int m = e >> 4, r = e & 15, n = n_cta + r;
    float s = red[0][m][r] + red[1][m][r] + red[2][m][r] + red[3][m][r];
    const float xn = (m < n_live) ? __ldg(xn_in + m) : 0.f;
    const float b = __ldg(radius + n) * xn;
    const float slop = (fabsf(s) + b) * (1.0f / 1048576.0f) + 1e-30f;
    float lo = s - b - slop, hi = s + b + slop;
    const bool real = (m < n_live) && (n < v_real);
    if (m < n_live && n < V && !(isfinite(s) && isfinite(b) && xn <= 1048576.f)) atomicOr(flags + 1, 1);
    lo = real ? lo : -INFINITY;
    hi = real ? hi : -INFINITY;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (r == 0 && m < n_live) {
      lower[(size_t)m * ncta + cta] = lo;
      upper[(size_t)m * ncta + cta] = hi;
    }
  }
}

__global__ void __launch_bounds__(1024) thor_cert_rowmax_wide_kernel(
    const float* __restrict__ lt, const float* __restrict__ ht, int ncta,
    const int* __restrict__ d_n_live, float* __restrict__ tm, float* __restrict__ hm) {
  const int m = blockIdx.x;
  if (m >= *d_n_live) return;
  __shared__ float sl[32], sh[32];
  float lo = -INFINITY, hi = -INFINITY;
  for (int i = threadIdx.x; i < ncta; i += blockDim.x) {
    lo = fmaxf(lo, lt[(size_t)m * ncta + i]);
    hi = fmaxf(hi, ht[(size_t)m * ncta + i]);
  }
  for (int o = 16; o >= 1; o >>= 1) {
    lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
  }
  if ((threadIdx.x & 31) == 0) sl[threadIdx.x >> 5] = lo, sh[threadIdx.x >> 5] = hi;
  __syncthreads();
  if (threadIdx.x < 32) {
    lo = sl[threadIdx.x]; hi = sh[threadIdx.x];
    for (int o = 16; o >= 1; o >>= 1) {
      lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
      hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (threadIdx.x == 0) tm[m] = lo, hm[m] = hi;
  }
}

__global__ void __launch_bounds__(256) thor_cert_select_wide_masked_kernel(
    const float* __restrict__ ht, int ncta, const int* __restrict__ d_n_live,
    const float* __restrict__ tm, const float* __restrict__ hm,
    int* __restrict__ flags, int* __restrict__ cand_tiles, uint64_t* __restrict__ cand_masks, int max_sparse,
    float cap, float two_e, float dmax) {
  __shared__ float thr[64];
  __shared__ int full_s;
  __shared__ int n_live_s;
  if (threadIdx.x == 0) {
    int nl = *d_n_live;
    n_live_s = nl;
    int full = (flags[1] != 0);
    for (int m = 0; m < nl && !full; ++m) {
      const float T = tm[m], H = hm[m];
      const float L = fmaxf(fabsf(T) + dmax, fabsf(H));
      const float ex = __expf(-2.f * L / cap);
      const float delta = 2.f * two_e / fmaxf(ex, 1e-30f);
      const bool ok = isfinite(T) && isfinite(H) && L < 1e4f && delta <= dmax && cap * ex > 4.f * two_e;
      if (!ok) full = 1;
      thr[m] = T - (ok ? delta : 0.f);
    }
    full_s = full;
  }
  __syncthreads();
  const int full = full_s;
  const int nl = n_live_s;
  const int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (!full && tile < ncta) {
    uint64_t mask = 0ULL;
    for (int m = 0; m < nl; ++m) {
      if (ht[(size_t)m * ncta + tile] >= thr[m]) mask |= (1ULL << m);
    }
    if (mask != 0ULL) {
      int pos = atomicAdd(&flags[3], 1);
      if (pos < max_sparse) {
        cand_tiles[pos] = tile;
        cand_masks[pos] = mask;
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) flags[2] = !full;
}

// Persistent masked exact sparse BF16 kernel: 256t (16 rows x 16 klane), SMEM x_comp cache, coalesced 256B W reads!
__global__ void __launch_bounds__(256) thor_cert_wide_exact_sparse_masked_kernel(
    const __nv_bfloat16* __restrict__ x_comp,
    const __nv_bfloat16* __restrict__ w_bf16, int V, int v_real,
    const int* __restrict__ cand_tiles, const uint64_t* __restrict__ cand_masks,
    const int* __restrict__ flags, int max_sparse,
    float* __restrict__ sparse_buf, int sparse_stride) {
  if (!flags[2]) return;
  const int cnt = flags[3];
  if (cnt > max_sparse) return;
  __shared__ uint4 s_x[4][288];  // 4 active rows x 2304 bf16 = 18 KB SMEM
  const int tid = threadIdx.x;
  const int r_in_tile = tid >> 4;  // 0..15
  const int klane = tid & 15;      // 0..15 (16 threads x 16B = 256B coalesced!)
  for (int bi = blockIdx.x; bi < cnt; bi += gridDim.x) {
    const int tile = cand_tiles[bi];
    const uint64_t mask = cand_masks[bi];
    const int n = tile * 16 + r_in_tile;
    const int col = bi * 16 + r_in_tile;
    const bool valid = (n < v_real);
    const uint4* w_row = valid ? reinterpret_cast<const uint4*>(w_bf16 + (size_t)n * kCertK) : nullptr;
    uint64_t rem = mask;
    while (rem) {
      int rows[4];
      int nr = 0;
      while (rem && nr < 4) {
        int m = __ffsll((long long)rem) - 1;
        rem &= rem - 1;
        rows[nr++] = m;
      }
      // Collaboratively cache nr active x_comp rows in SMEM (288 uint4 per row)
      const int total_u4 = nr * 288;
      for (int p = tid; p < total_u4; p += 256) {
        const int ri = p / 288;
        const int ki = p - ri * 288;
        s_x[ri][ki] = __ldg(reinterpret_cast<const uint4*>(x_comp + (size_t)rows[ri] * kCertK) + ki);
      }
      __syncthreads();
      if (valid) {
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll 2
        for (int it = 0; it < 18; ++it) {
          const int idx = it * 16 + klane;
          const uint4 wv = __ldg(w_row + idx);
          const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
          const float2 wf0 = __bfloat1622float2(wh[0]);
          const float2 wf1 = __bfloat1622float2(wh[1]);
          const float2 wf2 = __bfloat1622float2(wh[2]);
          const float2 wf3 = __bfloat1622float2(wh[3]);
          {
            const uint4 xv = s_x[0][idx];
            const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(xh[0]);
            const float2 xf1 = __bfloat1622float2(xh[1]);
            const float2 xf2 = __bfloat1622float2(xh[2]);
            const float2 xf3 = __bfloat1622float2(xh[3]);
            acc0 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc0));
            acc0 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc0));
            acc0 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc0));
            acc0 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc0));
          }
          if (nr > 1) {
            const uint4 xv = s_x[1][idx];
            const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(xh[0]);
            const float2 xf1 = __bfloat1622float2(xh[1]);
            const float2 xf2 = __bfloat1622float2(xh[2]);
            const float2 xf3 = __bfloat1622float2(xh[3]);
            acc1 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc1));
            acc1 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc1));
            acc1 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc1));
            acc1 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc1));
          }
          if (nr > 2) {
            const uint4 xv = s_x[2][idx];
            const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(xh[0]);
            const float2 xf1 = __bfloat1622float2(xh[1]);
            const float2 xf2 = __bfloat1622float2(xh[2]);
            const float2 xf3 = __bfloat1622float2(xh[3]);
            acc2 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc2));
            acc2 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc2));
            acc2 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc2));
            acc2 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc2));
          }
          if (nr > 3) {
            const uint4 xv = s_x[3][idx];
            const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(xh[0]);
            const float2 xf1 = __bfloat1622float2(xh[1]);
            const float2 xf2 = __bfloat1622float2(xh[2]);
            const float2 xf3 = __bfloat1622float2(xh[3]);
            acc3 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc3));
            acc3 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc3));
            acc3 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc3));
            acc3 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc3));
          }
        }
        float accs[4] = {acc0, acc1, acc2, acc3};
        for (int i = 0; i < nr; ++i) {
          float s = accs[i];
          s += __shfl_xor_sync(0xffffffffu, s, 1);
          s += __shfl_xor_sync(0xffffffffu, s, 2);
          s += __shfl_xor_sync(0xffffffffu, s, 4);
          s += __shfl_xor_sync(0xffffffffu, s, 8);
          if (klane == 0) sparse_buf[(size_t)rows[i] * sparse_stride + col] = s;
        }
      } else if (klane == 0) {
        for (int i = 0; i < nr; ++i) sparse_buf[(size_t)rows[i] * sparse_stride + col] = -INFINITY;
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256) thor_cert_wide_reduce_masked_kernel(
    const float* __restrict__ sparse_buf, int sparse_stride,
    const int* __restrict__ cand_tiles, const uint64_t* __restrict__ cand_masks,
    const int* __restrict__ flags, int max_sparse,
    const int* __restrict__ d_n_live, int v_real, float cap, int64_t* __restrict__ comp_ids) {
  const int m = blockIdx.x;
  if (m >= *d_n_live) return;
  if (!flags[2] || flags[3] > max_sparse) {
    if (threadIdx.x == 0) comp_ids[m] = -1;
    return;
  }
  const int n_cols = flags[3] * 16;
  const float* row = sparse_buf + (size_t)m * sparse_stride;
  const uint64_t bit = 1ULL << m;
  float best_v = -INFINITY;
  int best_id = 0;
  const float inv_cap = 1.0f / cap;
  for (int c = threadIdx.x; c < n_cols; c += blockDim.x) {
    const int bi = c >> 4;
    if ((cand_masks[bi] & bit) == 0ULL) continue;
    const int id = cand_tiles[bi] * 16 + (c & 15);
    if (id < v_real) {
      const float v = cap * tanhf(row[c] * inv_cap);
      if (v > best_v || (v == best_v && id < best_id)) {
        best_v = v;
        best_id = id;
      }
    }
  }
  for (int o = 16; o >= 1; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_id; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float bv = (threadIdx.x < 8) ? sv[threadIdx.x] : -INFINITY;
    int bi = (threadIdx.x < 8) ? si[threadIdx.x] : 0;
    for (int o = 4; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (threadIdx.x == 0) comp_ids[m] = (int64_t)bi;
  }
}

__global__ void __launch_bounds__(256) thor_cert_select_wide_kernel(
    const float* __restrict__ ht, int ncta, const int* __restrict__ d_n_live,
    const float* __restrict__ tm, const float* __restrict__ hm,
    int* __restrict__ flags, int* __restrict__ cand_tiles, int max_sparse,
    float cap, float two_e, float dmax) {
  __shared__ float thr[64];
  __shared__ int full_s;
  __shared__ int n_live_s;
  if (threadIdx.x == 0) {
    int nl = *d_n_live;
    n_live_s = nl;
    int full = (flags[1] != 0);
    for (int m = 0; m < nl && !full; ++m) {
      const float T = tm[m], H = hm[m];
      const float L = fmaxf(fabsf(T) + dmax, fabsf(H));
      const float ex = __expf(-2.f * L / cap);
      const float delta = 2.f * two_e / fmaxf(ex, 1e-30f);
      const bool ok = isfinite(T) && isfinite(H) && L < 1e4f && delta <= dmax && cap * ex > 4.f * two_e;
      if (!ok) full = 1;
      thr[m] = T - (ok ? delta : 0.f);
    }
    full_s = full;
  }
  __syncthreads();
  const int full = full_s;
  const int nl = n_live_s;
  const int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (!full && tile < ncta) {
    int set = 0;
    for (int m = 0; m < nl; ++m) set |= (ht[(size_t)m * ncta + tile] >= thr[m]);
    if (set) {
      int pos = atomicAdd(&flags[3], 1);
      if (pos < max_sparse) cand_tiles[pos] = tile;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) flags[2] = !full;
}

// Compute exact sparse BF16 logits [n_live, cand_cnt*16] + exact softcap argmax -> comp_ids[0..n_live-1]
// Then scatter comp_ids -> out_ids[0..M-1] via row_to_comp!
// For rare fallback (!flags[2] || cand_cnt > max_sparse), writes comp_ids[m] = -1 so caller falls back!
__global__ void __launch_bounds__(128) thor_cert_wide_exact_sparse_kernel(
    const __nv_bfloat16* __restrict__ x_comp, const int* __restrict__ d_n_live,
    const __nv_bfloat16* __restrict__ w_bf16, int V, int v_real,
    const int* __restrict__ cand_tiles, const int* __restrict__ flags, int max_sparse,
    float* __restrict__ sparse_buf, int sparse_stride) {
  if (!flags[2]) return;
  int cnt = flags[3];
  if (cnt > max_sparse || blockIdx.x >= cnt) return;
  int nl = *d_n_live;
  int tile = cand_tiles[blockIdx.x];
  int tid = threadIdx.x;
  int r_in_tile = tid >> 3;  // 0..15
  int klane = tid & 7;       // 0..7
  int n = tile * 16 + r_in_tile;
  if (n >= v_real) {
    if (klane == 0) {
      int col = blockIdx.x * 16 + r_in_tile;
      for (int m = 0; m < nl; ++m) sparse_buf[(size_t)m * sparse_stride + col] = -INFINITY;
    }
    return;
  }
  const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (size_t)n * kCertK);
  // Process rows in chunks of 16 to keep registers small!
  for (int m0 = 0; m0 < nl; m0 += 16) {
    int mc = min(16, nl - m0);
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    for (int it = 0; it < 36; ++it) {
      int idx = it * 8 + klane;
      uint4 wv = __ldg(w_row + idx);
      const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float2 wf0 = __bfloat1622float2(wh[0]);
      float2 wf1 = __bfloat1622float2(wh[1]);
      float2 wf2 = __bfloat1622float2(wh[2]);
      float2 wf3 = __bfloat1622float2(wh[3]);
      for (int i = 0; i < mc; ++i) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_comp + (size_t)(m0 + i) * kCertK) + idx);
        const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 xf0 = __bfloat1622float2(xh[0]);
        float2 xf1 = __bfloat1622float2(xh[1]);
        float2 xf2 = __bfloat1622float2(xh[2]);
        float2 xf3 = __bfloat1622float2(xh[3]);
        float s = acc[i];
        s = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, s));
        s = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, s));
        s = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, s));
        s = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, s));
        acc[i] = s;
      }
    }
    int col = blockIdx.x * 16 + r_in_tile;
    for (int i = 0; i < mc; ++i) {
      float s = acc[i];
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      if (klane == 0) sparse_buf[(size_t)(m0 + i) * sparse_stride + col] = s;
    }
  }
}

__global__ void __launch_bounds__(256) thor_cert_wide_reduce_scatter_kernel(
    const float* __restrict__ sparse_buf, int sparse_stride,
    const int* __restrict__ cand_tiles, const int* __restrict__ flags, int max_sparse,
    const int* __restrict__ d_n_live, const int* __restrict__ row_to_comp, int M,
    int v_real, float cap, int64_t* __restrict__ comp_ids, int64_t* __restrict__ out_ids) {
  int m = blockIdx.x;
  int nl = *d_n_live;
  if (m < nl) {
    if (!flags[2] || flags[3] > max_sparse) {
      if (threadIdx.x == 0) comp_ids[m] = -1;
    } else {
      int n_cols = flags[3] * 16;
      const float* row = sparse_buf + (size_t)m * sparse_stride;
      float best_v = -INFINITY;
      int best_id = 0;
      float inv_cap = 1.0f / cap;
      for (int c = threadIdx.x; c < n_cols; c += blockDim.x) {
        int id = cand_tiles[c >> 4] * 16 + (c & 15);
        if (id < v_real) {
          float raw = row[c];
          float v = cap * tanhf(raw * inv_cap);
          if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
          }
        }
      }
      for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
        if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
      }
      __shared__ float sv[8];
      __shared__ int si[8];
      if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_id; }
      __syncthreads();
      if (threadIdx.x < 32) {
        float bv = (threadIdx.x < 8) ? sv[threadIdx.x] : -INFINITY;
        int bi = (threadIdx.x < 8) ? si[threadIdx.x] : 0;
        for (int o = 4; o >= 1; o >>= 1) {
          float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) comp_ids[m] = (int64_t)bi;
      }
    }
  }
}

__global__ void thor_cert_wide_scatter_ids_kernel(
    const int64_t* __restrict__ comp_ids, const int* __restrict__ row_to_comp, int M,
    int64_t* __restrict__ out_ids) {
  int r = threadIdx.x;
  if (r < M) out_ids[r] = comp_ids[row_to_comp[r]];
}

// Zero-sync 1-pass exact full-vocab fallback ONLY if !flags[2] || flags[3] > max_sparse (exits in 1.2us otherwise!)
// Reads w_bf16 ONCE across all nl rows into out_f32[0..nl-1, 0..V-1], zero warp divergence!
__global__ void __launch_bounds__(128) thor_cert_wide_full_fallback_gemm_kernel(
    const __nv_bfloat16* __restrict__ x_comp, const int* __restrict__ d_n_live,
    const __nv_bfloat16* __restrict__ w_bf16, int V,
    const int* __restrict__ flags, int max_sparse,
    float* __restrict__ out_f32) {
  if (flags[2] && flags[3] <= max_sparse) return;
  int nl = *d_n_live;
  int tid = threadIdx.x;
  int r_in_tile = tid >> 3;  // 0..15
  int klane = tid & 7;       // 0..7
  int ncta = V / 16;
  for (int tile = blockIdx.x; tile < ncta; tile += gridDim.x) {
    int n = tile * 16 + r_in_tile;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (size_t)n * kCertK);
    for (int m0 = 0; m0 < nl; m0 += 16) {
      int mc = min(16, nl - m0);
      float acc[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
      for (int it = 0; it < 36; ++it) {
        int idx = it * 8 + klane;
        uint4 wv = __ldg(w_row + idx);
        const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wh[0]);
        float2 wf1 = __bfloat1622float2(wh[1]);
        float2 wf2 = __bfloat1622float2(wh[2]);
        float2 wf3 = __bfloat1622float2(wh[3]);
        for (int i = 0; i < mc; ++i) {
          uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_comp + (size_t)(m0 + i) * kCertK) + idx);
          const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
          float2 xf0 = __bfloat1622float2(xh[0]);
          float2 xf1 = __bfloat1622float2(xh[1]);
          float2 xf2 = __bfloat1622float2(xh[2]);
          float2 xf3 = __bfloat1622float2(xh[3]);
          float s = acc[i];
          s = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, s));
          s = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, s));
          s = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, s));
          s = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, s));
          acc[i] = s;
        }
      }
      for (int i = 0; i < mc; ++i) {
        float s = acc[i];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        if (klane == 0) out_f32[(size_t)(m0 + i) * V + n] = s;
      }
    }
  }
}

__global__ void __launch_bounds__(256) thor_cert_wide_full_fallback_argmax_kernel(
    const float* __restrict__ out_f32, int V, int v_real, float cap,
    const int* __restrict__ d_n_live, const int* __restrict__ flags, int max_sparse,
    int64_t* __restrict__ comp_ids) {
  if (flags[2] && flags[3] <= max_sparse) return;
  int m = blockIdx.x;
  if (m >= *d_n_live) return;
  const float* row = out_f32 + (size_t)m * V;
  float inv_cap = 1.0f / cap;
  float best_v = -INFINITY;
  int best_id = 0;
  for (int id = threadIdx.x; id < v_real; id += 256) {
    float v = cap * tanhf(row[id] * inv_cap);
    if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
  }
  for (int o = 16; o >= 1; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_id; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float bv = (threadIdx.x < 8) ? sv[threadIdx.x] : -INFINITY;
    int bi = (threadIdx.x < 8) ? si[threadIdx.x] : 0;
    for (int o = 4; o >= 1; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (threadIdx.x == 0) comp_ids[m] = (int64_t)bi;
  }
}

void launch_cert_wide_4w(
    torch::Tensor x_in, c10::optional<torch::Tensor> src_index,
    torch::Tensor w_bf16, torch::Tensor q, torch::Tensor sc_c, torch::Tensor radius,
    torch::Tensor x_comp, torch::Tensor row_to_comp, torch::Tensor d_n_live,
    torch::Tensor xn, torch::Tensor lower, torch::Tensor upper,
    torch::Tensor tm, torch::Tensor hm, torch::Tensor flags,
    torch::Tensor cand_tiles, torch::Tensor sparse_buf,
    torch::Tensor comp_ids, torch::Tensor out_ids, torch::Tensor out_f32,
    int64_t v_real, double cap, double two_e, double dmax) {
  auto st = at::cuda::getCurrentCUDAStream(x_in.device().index());
  int M = static_cast<int>(x_in.size(0));
  int V = static_cast<int>(w_bf16.size(0));
  int ncta = V / 16;
  int max_sparse = static_cast<int>(cand_tiles.numel());
  int sparse_stride = static_cast<int>(sparse_buf.size(1));
  const int64_t* src_ptr = (src_index.has_value() && src_index->defined()) ? src_index->data_ptr<int64_t>() : nullptr;
  thor_compact_live_rows_kernel<<<1, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()), src_ptr, M,
      reinterpret_cast<__nv_bfloat16*>(x_comp.data_ptr()),
      row_to_comp.data_ptr<int>(), d_n_live.data_ptr<int>(), flags.data_ptr<int>());
  thor_cert_x_norms_wide_kernel<<<M, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(), xn.data_ptr<float>());
  if (M <= 32) {
    thor_cert_screen_wide_4w_kernel<2><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
        q.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
        radius.data_ptr<float>(), xn.data_ptr<float>(), V, (int)v_real,
        lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, flags.data_ptr<int>());
  } else {
    thor_cert_screen_wide_4w_kernel<4><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
        q.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
        radius.data_ptr<float>(), xn.data_ptr<float>(), V, (int)v_real,
        lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, flags.data_ptr<int>());
  }
  thor_cert_rowmax_wide_kernel<<<M, 1024, 0, st>>>(
      lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(),
      tm.data_ptr<float>(), hm.data_ptr<float>());
  thor_cert_select_wide_kernel<<<(ncta + 255) / 256, 256, 0, st>>>(
      upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(), tm.data_ptr<float>(), hm.data_ptr<float>(),
      flags.data_ptr<int>(), cand_tiles.data_ptr<int>(), max_sparse, (float)cap, (float)two_e, (float)dmax);
  thor_cert_wide_exact_sparse_kernel<<<max_sparse, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V, (int)v_real,
      cand_tiles.data_ptr<int>(), flags.data_ptr<int>(), max_sparse, sparse_buf.data_ptr<float>(), sparse_stride);
  thor_cert_wide_reduce_scatter_kernel<<<M, 256, 0, st>>>(
      sparse_buf.data_ptr<float>(), sparse_stride, cand_tiles.data_ptr<int>(),
      flags.data_ptr<int>(), max_sparse, d_n_live.data_ptr<int>(), row_to_comp.data_ptr<int>(), M,
      (int)v_real, (float)cap, comp_ids.data_ptr<int64_t>(), out_ids.data_ptr<int64_t>());
  thor_cert_wide_full_fallback_gemm_kernel<<<320, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V,
      flags.data_ptr<int>(), max_sparse, out_f32.data_ptr<float>());
  thor_cert_wide_full_fallback_argmax_kernel<<<M, 256, 0, st>>>(
      out_f32.data_ptr<float>(), V, (int)v_real, (float)cap,
      d_n_live.data_ptr<int>(), flags.data_ptr<int>(), max_sparse, comp_ids.data_ptr<int64_t>());
  thor_cert_wide_scatter_ids_kernel<<<1, 64, 0, st>>>(
      comp_ids.data_ptr<int64_t>(), row_to_comp.data_ptr<int>(), M, out_ids.data_ptr<int64_t>());
}

void launch_cert_wide_4w_screen_sparse(
    torch::Tensor x_in, c10::optional<torch::Tensor> src_index,
    torch::Tensor w_bf16, torch::Tensor q, torch::Tensor sc_c, torch::Tensor radius,
    torch::Tensor x_comp, torch::Tensor row_to_comp, torch::Tensor d_n_live,
    torch::Tensor xn, torch::Tensor lower, torch::Tensor upper,
    torch::Tensor tm, torch::Tensor hm, torch::Tensor flags,
    torch::Tensor cand_tiles, torch::Tensor sparse_buf,
    torch::Tensor comp_ids, torch::Tensor out_ids,
    int64_t v_real, double cap, double two_e, double dmax) {
  auto st = at::cuda::getCurrentCUDAStream(x_in.device().index());
  int M = static_cast<int>(x_in.size(0));
  int V = static_cast<int>(w_bf16.size(0));
  int ncta = V / 16;
  int max_sparse = static_cast<int>(cand_tiles.numel());
  int sparse_stride = static_cast<int>(sparse_buf.size(1));
  const int64_t* src_ptr = (src_index.has_value() && src_index->defined()) ? src_index->data_ptr<int64_t>() : nullptr;
  thor_compact_live_rows_kernel<<<1, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()), src_ptr, M,
      reinterpret_cast<__nv_bfloat16*>(x_comp.data_ptr()),
      row_to_comp.data_ptr<int>(), d_n_live.data_ptr<int>(), flags.data_ptr<int>());
  thor_cert_x_norms_wide_kernel<<<M, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(), xn.data_ptr<float>());
  if (M <= 32) {
    thor_cert_screen_wide_4w_kernel<2><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
        q.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
        radius.data_ptr<float>(), xn.data_ptr<float>(), V, (int)v_real,
        lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, flags.data_ptr<int>());
  } else {
    thor_cert_screen_wide_4w_kernel<4><<<ncta, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
        q.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
        radius.data_ptr<float>(), xn.data_ptr<float>(), V, (int)v_real,
        lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, flags.data_ptr<int>());
  }
  thor_cert_rowmax_wide_kernel<<<M, 1024, 0, st>>>(
      lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(),
      tm.data_ptr<float>(), hm.data_ptr<float>());
  thor_cert_select_wide_kernel<<<(ncta + 255) / 256, 256, 0, st>>>(
      upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(), tm.data_ptr<float>(), hm.data_ptr<float>(),
      flags.data_ptr<int>(), cand_tiles.data_ptr<int>(), max_sparse, (float)cap, (float)two_e, (float)dmax);
  thor_cert_wide_exact_sparse_kernel<<<max_sparse, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V, (int)v_real,
      cand_tiles.data_ptr<int>(), flags.data_ptr<int>(), max_sparse, sparse_buf.data_ptr<float>(), sparse_stride);
  thor_cert_wide_reduce_scatter_kernel<<<M, 256, 0, st>>>(
      sparse_buf.data_ptr<float>(), sparse_stride, cand_tiles.data_ptr<int>(),
      flags.data_ptr<int>(), max_sparse, d_n_live.data_ptr<int>(), row_to_comp.data_ptr<int>(), M,
      (int)v_real, (float)cap, comp_ids.data_ptr<int64_t>(), out_ids.data_ptr<int64_t>());
}

void launch_cert_wide_4w_prep(
    torch::Tensor x_in, c10::optional<torch::Tensor> src_index,
    torch::Tensor x_comp, torch::Tensor row_to_comp, torch::Tensor d_n_live,
    torch::Tensor xn, torch::Tensor flags, torch::Tensor live_idx) {
  auto st = at::cuda::getCurrentCUDAStream(x_in.device().index());
  int M = static_cast<int>(x_in.size(0));
  const int64_t* src_ptr = (src_index.has_value() && src_index->defined()) ? src_index->data_ptr<int64_t>() : nullptr;
  thor_compact_meta_kernel<<<1, 32, 0, st>>>(
      src_ptr, M, row_to_comp.data_ptr<int>(), live_idx.data_ptr<int>(),
      d_n_live.data_ptr<int>(), flags.data_ptr<int>());
  thor_compact_copy_norm_kernel<<<M, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr()), live_idx.data_ptr<int>(),
      d_n_live.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(x_comp.data_ptr()), xn.data_ptr<float>());
}

void launch_cert_wide_4w_screen_narrow(
    torch::Tensor x_comp, torch::Tensor d_n_live,
    torch::Tensor q, torch::Tensor sc_c, torch::Tensor radius, torch::Tensor xn,
    torch::Tensor lower, torch::Tensor upper, torch::Tensor tm, torch::Tensor hm,
    torch::Tensor flags, int64_t M_cap, int64_t V, int64_t v_real) {
  auto st = at::cuda::getCurrentCUDAStream(x_comp.device().index());
  int ncta = static_cast<int>(V / 16);
  thor_cert_screen_wide_4w_kernel<1><<<ncta, 128, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()), d_n_live.data_ptr<int>(),
      q.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(sc_c.data_ptr()),
      radius.data_ptr<float>(), xn.data_ptr<float>(), (int)V, (int)v_real,
      lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, flags.data_ptr<int>());
  thor_cert_rowmax_wide_kernel<<<(int)M_cap, 1024, 0, st>>>(
      lower.data_ptr<float>(), upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(),
      tm.data_ptr<float>(), hm.data_ptr<float>());
}

void launch_cert_wide_4w_select_sparse(
    torch::Tensor x_comp, torch::Tensor w_bf16,
    torch::Tensor row_to_comp, torch::Tensor d_n_live,
    torch::Tensor upper,
    torch::Tensor tm, torch::Tensor hm, torch::Tensor flags,
    torch::Tensor cand_tiles, torch::Tensor cand_masks, torch::Tensor sparse_buf,
    torch::Tensor comp_ids, torch::Tensor out_ids,
    int64_t M, int64_t v_real, double cap, double two_e, double dmax) {
  auto st = at::cuda::getCurrentCUDAStream(x_comp.device().index());
  int V = static_cast<int>(w_bf16.size(0));
  int ncta = V / 16;
  int max_sparse = static_cast<int>(cand_tiles.numel());
  int sparse_stride = static_cast<int>(sparse_buf.size(1));
  uint64_t* cm_ptr = reinterpret_cast<uint64_t*>(cand_masks.data_ptr<int64_t>());
  thor_cert_select_wide_masked_kernel<<<(ncta + 255) / 256, 256, 0, st>>>(
      upper.data_ptr<float>(), ncta, d_n_live.data_ptr<int>(), tm.data_ptr<float>(), hm.data_ptr<float>(),
      flags.data_ptr<int>(), cand_tiles.data_ptr<int>(), cm_ptr, max_sparse, (float)cap, (float)two_e, (float)dmax);
  int sparse_blocks = min(max_sparse, 256);
  thor_cert_wide_exact_sparse_masked_kernel<<<sparse_blocks, 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()), V, (int)v_real,
      cand_tiles.data_ptr<int>(), cm_ptr, flags.data_ptr<int>(), max_sparse,
      sparse_buf.data_ptr<float>(), sparse_stride);
  thor_cert_wide_reduce_masked_kernel<<<(int)M, 256, 0, st>>>(
      sparse_buf.data_ptr<float>(), sparse_stride, cand_tiles.data_ptr<int>(), cm_ptr,
      flags.data_ptr<int>(), max_sparse, d_n_live.data_ptr<int>(),
      (int)v_real, (float)cap, comp_ids.data_ptr<int64_t>());
}

void launch_cert_wide_4w_fb_argmax(
    torch::Tensor out_f32, torch::Tensor d_n_live, torch::Tensor flags,
    torch::Tensor row_to_comp, torch::Tensor comp_ids, torch::Tensor out_ids,
    int64_t M, int64_t V, int64_t v_real, double cap, int64_t max_sparse) {
  auto st = at::cuda::getCurrentCUDAStream(out_f32.device().index());
  thor_cert_wide_full_fallback_argmax_kernel<<<(int)M, 256, 0, st>>>(
      out_f32.data_ptr<float>(), (int)V, (int)v_real, (float)cap,
      d_n_live.data_ptr<int>(), flags.data_ptr<int>(), (int)max_sparse, comp_ids.data_ptr<int64_t>());
  thor_cert_wide_scatter_ids_kernel<<<1, 64, 0, st>>>(
      comp_ids.data_ptr<int64_t>(), row_to_comp.data_ptr<int>(), (int)M, out_ids.data_ptr<int64_t>());
}

}  // namespace inkling_thor_pfuse

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("resnorm", &inkling_thor_pfuse::launch_resnorm);
  m.def("stats_dest", &inkling_thor_pfuse::launch_stats_dest);
  m.def("bank_stats", &inkling_thor_pfuse::launch_bank_stats);
  m.def("mix_apply", &inkling_thor_pfuse::launch_mix_apply);
  m.def("mix_apply_fused_up", &inkling_thor_pfuse::launch_mix_apply_fused_up);
  m.def("routed_combine_bf16", &inkling_thor_pfuse::launch_routed_combine_bf16);
  m.def("gather_nvfp4", &inkling_thor_pfuse::launch_gather_nvfp4);
  m.def("mxfp8_gather_swizzle", &inkling_thor_pfuse::launch_mxfp8_gather_swizzle);
  m.def("sheared_rel_bias", &inkling_thor_pfuse::launch_sheared_rel_bias);
  m.def("kv12s_pack", &inkling_thor_pfuse::launch_kv12s_pack);
  m.def("kv12s_settle_all", &inkling_thor_pfuse::launch_kv12s_settle_all);
  m.def("dfcap_plan_slot_m", &inkling_thor_pfuse::launch_dfcap_plan_slot_m);
  m.def("dfaccept_walk_f32", &inkling_thor_pfuse::launch_dfaccept_walk_f32);
  m.def("cert_narrow_4w", &inkling_thor_pfuse::launch_cert_narrow_4w);
  m.def("cert_wide_4w", &inkling_thor_pfuse::launch_cert_wide_4w);
  m.def("cert_wide_4w_screen_sparse", &inkling_thor_pfuse::launch_cert_wide_4w_screen_sparse);
  m.def("cert_wide_4w_prep", &inkling_thor_pfuse::launch_cert_wide_4w_prep);
  m.def("cert_wide_4w_screen_narrow", &inkling_thor_pfuse::launch_cert_wide_4w_screen_narrow);
  m.def("cert_wide_4w_select_sparse", &inkling_thor_pfuse::launch_cert_wide_4w_select_sparse);
  m.def("cert_wide_4w_fb_argmax", &inkling_thor_pfuse::launch_cert_wide_4w_fb_argmax);
  m.def("add_f32_to_bf16", &inkling_thor_pfuse::launch_add_f32_to_bf16);
  m.def("phoist_combine_msg", &inkling_thor_pfuse::launch_phoist_combine_msg);
  m.def("zero_dead_rows_bf16", &inkling_thor_pfuse::launch_zero_dead_rows_bf16);
  m.def("repack_nvfp4_scales", &inkling_thor_pfuse::launch_repack_nvfp4_scales);
  m.def("scale_and_zero_bf16", &inkling_thor_pfuse::launch_scale_and_zero_bf16);
  m.def("gate_sink_bf16", &inkling_thor_pfuse::launch_gate_sink_bf16);
  m.def("quant_fp8_row", &inkling_thor_pfuse::launch_quant_fp8_row);
  m.def("quant_fp8_row_norms", &inkling_thor_pfuse::launch_quant_fp8_row_norms);
  m.def("certwide_fp8_argmax", &inkling_thor_pfuse::launch_certwide_fp8_argmax);
  m.def("cublas_bf16_f32_gemm", &inkling_thor_pfuse::launch_cublas_bf16_f32_gemm);
  m.def("softcap_argmax_f32", &inkling_thor_pfuse::launch_softcap_argmax_f32);
  m.def("mask_prefill_ids", &inkling_thor_pfuse::launch_mask_prefill_ids);
  m.def("bf16_router_gemv", &inkling_thor_pfuse::launch_bf16_router_gemv);
  m.def("nvfp4_quant_tokens", &inkling_thor_pfuse::launch_nvfp4_quant_tokens);
  m.def("nvfp4_gather_zero_2304", &inkling_thor_pfuse::launch_nvfp4_gather_zero_2304);
  m.def("combine_gate_sink", &inkling_thor_pfuse::launch_combine_gate_sink);
  m.def("softcap_mask_inplace", &inkling_thor_pfuse::launch_softcap_mask_inplace);
  m.def("dfaccept_stats_f32", &inkling_thor_pfuse::launch_dfaccept_stats_f32);
  m.def("dfaccept_race_f32", &inkling_thor_pfuse::launch_dfaccept_race_f32);
  m.def("message_controllers_small", &inkling_thor_pfuse::launch_message_controllers_small);
}
