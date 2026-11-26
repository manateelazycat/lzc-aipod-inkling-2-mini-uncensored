// Thor sm_110a BF16-input v5 twin of SGLang routed_quant.cuh::swiglu_quantize_routed<1152>.
// Dual-path dispatch for peak speed across BOTH decode/TTFT (rows<=1024) AND 8K+ prefill (rows>1024):
//   - Small batch (rows <= 1024): 288 threads/block (kSplit=4, E=4, 1 CTA per row) + fast active-only zero_tails!
//   - Large prefill (rows > 1024): 96 threads/block (kSplit=1, E=16, uint2 values + uint32 packed scales, 44L=89ms!)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling_thor_bf16_swiglu {

constexpr int kMaxExperts = 1024;
constexpr float kFltMax = 3.4028234663852886e38f;

__device__ __forceinline__ float e4m3_round(float v, uint8_t& bits) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
  bits = pair & 0xFF;
  uint32_t halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
  return __half2float(__ushort_as_half(halves & 0xFFFF));
}

__device__ __forceinline__ uint32_t e2m1_pack(float low, float high, float& rlow, float& rhigh) {
  uint32_t packed, halves;
  asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; "
      "cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
      : "=r"(packed), "=r"(halves)
      : "f"(low), "f"(high));
  rlow = __half2float(__ushort_as_half(halves & 0xFFFF));
  rhigh = __half2float(__ushort_as_half(halves >> 16));
  return packed;
}

__device__ __forceinline__ float rcp_approx(float v) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
}

__device__ __forceinline__ float capped_swiglu(
    float gate, float up, float gamma, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap) {
  float sigmoid;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; "
      "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 %0, t; }"
      : "=f"(sigmoid)
      : "f"(gate));
  if (gate_cap > 0.0f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fmul_rn(gate, inv_gate_cap)));
    gate = __fmul_rn(gate_cap, t);
  }
  if (up_cap > 0.0f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fmul_rn(up, inv_up_cap)));
    up = __fmul_rn(up_cap, t);
  }
  return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

__device__ __forceinline__ int64_t scale_base(int const* offsets, int expert, int scale_k) {
  return int64_t((offsets[expert] - offsets[0] + expert * 127) / 128 * 128) * scale_k;
}

__device__ __forceinline__ int scale_offset(int local, int col, int scale_k) {
  return ((local / 128) * (scale_k / 4) + col / 4) * 512 + (local % 32) * 16 + ((local / 32) % 4) * 4 + col % 4;
}

__device__ __forceinline__ int row_expert(int const* offsets, int experts, int row) {
  int lo = 0, hi = experts;
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    if (offsets[mid] <= row) lo = mid;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ void zero_tails(int const* offsets, int experts, uint8_t* x_scales, int scale_k) {
  int const atoms = scale_k / 4;
  int const lane = threadIdx.x & 31;
  int const warps = blockDim.x >> 5;
  for (int item = blockIdx.x * warps + (threadIdx.x >> 5); item < experts * atoms; item += gridDim.x * warps) {
    int e = item / atoms;
    int count = offsets[e + 1] - offsets[e];
    int used = count % 128;
    if (used == 0) continue;
    uint32_t* atom = reinterpret_cast<uint32_t*>(
        x_scales + scale_base(offsets, e, scale_k) + (int64_t(count / 128) * atoms + item % atoms) * 512 + lane * 16);
    if (lane >= used) {
      *reinterpret_cast<uint4*>(atom) = make_uint4(0u, 0u, 0u, 0u);
    } else {
      if (lane + 32 >= used) atom[1] = 0u;
      if (lane + 64 >= used) {
        *reinterpret_cast<uint2*>(atom + 2) = make_uint2(0u, 0u);
      } else if (lane + 96 >= used) {
        atom[3] = 0u;
      }
    }
  }
}

// Fast small-batch path (rows <= 1024): 288 threads/block (kSplit=4, E=4) -> 3x lower latency on C=1/C=8/TTFT!
__global__ void __launch_bounds__(288) bf16_swiglu_quantize_small_1152(
    __nv_bfloat16 const* __restrict__ acc,
    float const* __restrict__ gammas,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ amax_out,
    int const* __restrict__ offsets,
    int experts,
    float gate_cap,
    float up_cap) {
  constexpr int kN = 1152;
  constexpr int kScaleK = 72;
  float const inv_gate_cap = gate_cap > 0.0f ? (1.0f / gate_cap) : 0.0f;
  float const inv_up_cap = up_cap > 0.0f ? (1.0f / up_cap) : 0.0f;

  __shared__ int s_offsets[kMaxExperts + 1];
  __shared__ float s_wmax[9];
  __shared__ float s_enc_dec[2];

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");

  int const tid = threadIdx.x;
  for (int i = tid; i <= experts; i += 288) s_offsets[i] = offsets[i];
  __syncthreads();

  int const block = tid >> 2;
  int const part = tid & 3;
  int const row = s_offsets[0] + blockIdx.x;
  if (row < s_offsets[experts]) {
    int const expert = row_expert(s_offsets, experts, row);
    __nv_bfloat16 const* src = acc + int64_t(row) * (2 * kN) + block * 32 + part * 8;
    float const gamma = gammas[row];
    uint4 const raw = *reinterpret_cast<uint4 const*>(src);
    __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(&raw);
    float v[4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 gu = __bfloat1622float2(h2[i]);
      float val = __bfloat162float(__float2bfloat16_rn(
          capped_swiglu(gu.x, gu.y, gamma, gate_cap, inv_gate_cap, up_cap, inv_up_cap)));
      v[i] = val;
      m = fmaxf(m, fabsf(val));
    }
    // 4-thread block_max within warp
    float bmax = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFF, bmax, 2));
    // Warp max -> block max
    float wmax = bmax;
    wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, 4));
    wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, 8));
    wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, 16));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
      float amax = s_wmax[0];
#pragma unroll
      for (int w = 1; w < 9; ++w) amax = fmaxf(amax, s_wmax[w]);
      float enc = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
      s_enc_dec[0] = enc;
      s_enc_dec[1] = __fdiv_rn(1.0f, enc);
      s_wmax[0] = amax;
      amax_out[row] = amax;
    }
    __syncthreads();
    float const amax = s_wmax[0];
    float const encoder = s_enc_dec[0];
    float const decoder = s_enc_dec[1];
    float const outer = __fmul_rn(amax, float(1.0 / 1536.0));

    uint8_t bits6, bits4;
    float const scale6 = e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
    float const scale4 = e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
    float const inverse6 = fminf(rcp_approx(__fmul_rn(scale6, decoder)), kFltMax);
    float const inverse4 = fminf(rcp_approx(__fmul_rn(scale4, decoder)), kFltMax);
    uint32_t p6 = 0, p4 = 0;
    float e6 = 0.0f, e4 = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float r0, r1;
      p6 |= e2m1_pack(__fmul_rn(v[2 * i], inverse6), __fmul_rn(v[2 * i + 1], inverse6), r0, r1) << (8 * i);
      e6 = __fadd_rn(e6, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[2 * i])),
                                   fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[2 * i + 1]))));
      p4 |= e2m1_pack(__fmul_rn(v[2 * i], inverse4), __fmul_rn(v[2 * i + 1], inverse4), r0, r1) << (8 * i);
      e4 = __fadd_rn(e4, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[2 * i])),
                                   fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[2 * i + 1]))));
    }
    e6 = __fadd_rn(e6, __shfl_xor_sync(0xFFFFFFFF, e6, 1));
    e6 = __fadd_rn(e6, __shfl_xor_sync(0xFFFFFFFF, e6, 2));
    e4 = __fadd_rn(e4, __shfl_xor_sync(0xFFFFFFFF, e4, 1));
    e4 = __fadd_rn(e4, __shfl_xor_sync(0xFFFFFFFF, e4, 2));
    bool const choose4 = e4 < e6;
    uint16_t const packed = uint16_t(choose4 ? p4 : p6);
    *reinterpret_cast<uint16_t*>(values + int64_t(row) * (kN / 2) + block * 8 + part * 2) = packed;
    if (part == 0) {
      x_scales[scale_base(s_offsets, expert, kScaleK) + scale_offset(row - s_offsets[expert], block, kScaleK)] =
          choose4 ? bits4 : bits6;
    }
  }
  zero_tails(s_offsets, experts, x_scales, kScaleK);
}

// High-bandwidth large-prefill path (rows > 1024): 96 threads (3 warps), uint2 values + uint32 packed scales!
__global__ void __launch_bounds__(96, 8) bf16_swiglu_quantize_large_1152(
    __nv_bfloat16 const* __restrict__ acc,
    float const* __restrict__ gammas,
    uint8_t* __restrict__ values,
    uint8_t* __restrict__ x_scales,
    float* __restrict__ amax_out,
    int const* __restrict__ offsets,
    int experts,
    float gate_cap,
    float up_cap) {
  constexpr int kN = 1152;
  constexpr int kBlocks = kN / 16;  // 72
  constexpr int kScaleK = 72;
  constexpr int kAtoms = 18;

  float const inv_gate_cap = gate_cap > 0.0f ? (1.0f / gate_cap) : 0.0f;
  float const inv_up_cap = up_cap > 0.0f ? (1.0f / up_cap) : 0.0f;

  __shared__ int s_offsets[kMaxExperts + 1];
  __shared__ float s_wmax[3];

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const wid = tid >> 5;
  for (int i = tid; i <= experts; i += 96) s_offsets[i] = offsets[i];
  __syncthreads();

  bool const active = tid < kBlocks;
  int const total_rows = s_offsets[experts];
  int const row_start = s_offsets[0];
  int cur_e = 0;

  for (int row = row_start + blockIdx.x; row < total_rows; row += gridDim.x) {
    while (cur_e + 1 < experts && s_offsets[cur_e + 1] <= row) ++cur_e;
    if (s_offsets[cur_e] > row) cur_e = row_expert(s_offsets, experts, row);
    int const expert = cur_e;

    float v[16];
    float bmax = 0.0f;
    if (active) {
      __nv_bfloat16 const* src = acc + int64_t(row) * (2 * kN) + tid * 32;
      float const gamma = gammas[row];
      uint4 const raw0 = *reinterpret_cast<uint4 const*>(src);
      uint4 const raw1 = *reinterpret_cast<uint4 const*>(src + 8);
      uint4 const raw2 = *reinterpret_cast<uint4 const*>(src + 16);
      uint4 const raw3 = *reinterpret_cast<uint4 const*>(src + 24);
      uint4 const raws[4] = {raw0, raw1, raw2, raw3};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(&raws[c]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 gu = __bfloat1622float2(h2[j]);
          float val = __bfloat162float(__float2bfloat16_rn(
              capped_swiglu(gu.x, gu.y, gamma, gate_cap, inv_gate_cap, up_cap, inv_up_cap)));
          v[c * 4 + j] = val;
          bmax = fmaxf(bmax, fabsf(val));
        }
      }
    }

    float wmax = bmax;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1)
      wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFF, wmax, s));
    if (lane == 0) s_wmax[wid] = wmax;
    __syncthreads();

    float const amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), s_wmax[2]);
    if (tid == 0) amax_out[row] = amax;

    uint32_t sbyte = 0u;
    if (active) {
      float const encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
      float const decoder = __fdiv_rn(1.0f, encoder);
      float const outer = __fmul_rn(amax, float(1.0 / 1536.0));

      uint8_t bits6, bits4;
      float const scale6 = e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f), bits6);
      float const scale4 = e4m3_round(fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.0f), bits4);
      float const inverse6 = fminf(rcp_approx(__fmul_rn(scale6, decoder)), kFltMax);
      float const inverse4 = fminf(rcp_approx(__fmul_rn(scale4, decoder)), kFltMax);

      uint32_t p6_lo = 0, p6_hi = 0, p4_lo = 0, p4_hi = 0;
      float e6_lo = 0.0f, e4_lo = 0.0f, e6_hi = 0.0f, e4_hi = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6_lo |= e2m1_pack(__fmul_rn(v[2 * i], inverse6), __fmul_rn(v[2 * i + 1], inverse6), r0, r1) << (8 * i);
        e6_lo = __fadd_rn(e6_lo, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[2 * i])),
                                           fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[2 * i + 1]))));
        p4_lo |= e2m1_pack(__fmul_rn(v[2 * i], inverse4), __fmul_rn(v[2 * i + 1], inverse4), r0, r1) << (8 * i);
        e4_lo = __fadd_rn(e4_lo, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[2 * i])),
                                           fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[2 * i + 1]))));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6_hi |= e2m1_pack(__fmul_rn(v[8 + 2 * i], inverse6), __fmul_rn(v[8 + 2 * i + 1], inverse6), r0, r1) << (8 * i);
        e6_hi = __fadd_rn(e6_hi, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), v[8 + 2 * i])),
                                           fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), v[8 + 2 * i + 1]))));
        p4_hi |= e2m1_pack(__fmul_rn(v[8 + 2 * i], inverse4), __fmul_rn(v[8 + 2 * i + 1], inverse4), r0, r1) << (8 * i);
        e4_hi = __fadd_rn(e4_hi, __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), v[8 + 2 * i])),
                                           fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), v[8 + 2 * i + 1]))));
      }
      bool const choose4 = __fadd_rn(e4_lo, e4_hi) < __fadd_rn(e6_lo, e6_hi);
      uint2 packed = make_uint2(choose4 ? p4_lo : p6_lo, choose4 ? p4_hi : p6_hi);
      sbyte = uint32_t(choose4 ? bits4 : bits6);
      *reinterpret_cast<uint2*>(values + int64_t(row) * (kN / 2) + tid * 8) = packed;
    }

    uint32_t const s1 = __shfl_down_sync(0xFFFFFFFF, sbyte, 1);
    uint32_t const s2 = __shfl_down_sync(0xFFFFFFFF, sbyte, 2);
    uint32_t const s3 = __shfl_down_sync(0xFFFFFFFF, sbyte, 3);
    if (active && (tid & 3) == 0) {
      uint32_t const packed_sc = sbyte | (s1 << 8) | (s2 << 16) | (s3 << 24);
      int const local = row - s_offsets[expert];
      int const col4 = tid >> 2;
      int64_t const off = scale_base(s_offsets, expert, kScaleK) +
                          int64_t((local / 128) * kAtoms + col4) * 512 +
                          (local % 32) * 16 + ((local / 32) % 4) * 4;
      *reinterpret_cast<uint32_t*>(x_scales + off) = packed_sc;
    }
    __syncthreads();
  }
  zero_tails(s_offsets, experts, x_scales, kScaleK);
}

void bf16_swiglu_quantize_1152(
    torch::Tensor acc,
    torch::Tensor gammas,
    torch::Tensor values,
    torch::Tensor x_scales,
    torch::Tensor amax_out,
    torch::Tensor offsets,
    double gate_cap,
    double up_cap,
    int64_t sm_count) {
  int const experts = static_cast<int>(offsets.numel() - 1);
  int const rows = static_cast<int>(acc.size(0));
  if (rows <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(acc.get_device());
  cudaLaunchConfig_t cfg{};
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto const* acc_ptr = reinterpret_cast<__nv_bfloat16 const*>(acc.data_ptr());
  auto const* g_ptr = gammas.data_ptr<float>();
  auto* v_ptr = values.data_ptr<uint8_t>();
  auto* s_ptr = x_scales.data_ptr<uint8_t>();
  auto* a_ptr = amax_out.data_ptr<float>();
  auto const* o_ptr = offsets.data_ptr<int>();
  float gc = static_cast<float>(gate_cap);
  float uc = static_cast<float>(up_cap);
  if (rows <= 1024) {
    cfg.gridDim = dim3(rows, 1, 1);
    cfg.blockDim = dim3(288, 1, 1);
    cudaLaunchKernelEx(&cfg, bf16_swiglu_quantize_small_1152, acc_ptr, g_ptr, v_ptr, s_ptr, a_ptr, o_ptr, experts, gc, uc);
  } else {
    int blocks = std::min<int>(rows, std::max<int>(1, static_cast<int>(sm_count) * 16));
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(96, 1, 1);
    cudaLaunchKernelEx(&cfg, bf16_swiglu_quantize_large_1152, acc_ptr, g_ptr, v_ptr, s_ptr, a_ptr, o_ptr, experts, gc, uc);
  }
}

}  // namespace inkling_thor_bf16_swiglu

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_swiglu_quantize_1152", &inkling_thor_bf16_swiglu::bf16_swiglu_quantize_1152);
}
