// Thor sm_110a tcgen05 (140.7 TFLOPS BF16) GEMM on pico's exact 12-bit packed `bf16x` weights (v9 production).
//
// Key Thor sm_110a insight: tcgen05 kernels are capped at occ=1 CTA/SM on Blackwell.
// v6 (256 threads/CTA) used only 25% of SM warp occupancy (~148 GB/s).
// v9 packs SLABS=3 (768 threads = 24 warps/CTA, BK=192, STAGES=2, 69-80 regs, 0 spills, 108-192 KB SMEM),
// filling each SM to 75% warp occupancy within 1 CTA/SM -> 215-225+ GB/s on 12-bit weights!
//
// Supports:
//   - Plain & stacked-region GEMMs (wo, qkvr_swa, qkvr_glob, lm_head)
//   - BF16 and FP32 outputs, M=1..128, K % 64 == 0, K <= 4096, N % 8 == 0
//   - CUDA-graph safe (zero allocations, zero host syncs), bit-exact bf16x decode (cos=1.0000000).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace thor_bf16x {

constexpr int kBM = 128;
constexpr int kSlabK = 64;
constexpr int kStepK = 32;
constexpr int kSlabs = 3;
constexpr int kStages = 2;
constexpr int kThreads = kSlabs * 256;  // 768 threads = 24 warps/CTA
constexpr int kSlabBytesA = kBM * kSlabK * 2;  // 16384 B

__host__ __device__ constexpr size_t bf16x_raw_off(size_t T) {
  return (T * 388 + 255) & ~(size_t)255;
}

template <uint32_t M>
__device__ __forceinline__ uint32_t mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}

__device__ __forceinline__ uint4 bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}

__device__ __forceinline__ uint4 ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
      "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e));
  return v;
}

__device__ __forceinline__ void cp_async16_zfill(void* smem, const void* gmem, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem), "r"(live ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

__device__ __forceinline__ uint64_t make_smem_desc_128b(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= uint64_t((smem_addr >> 4) & 0x3FFFu);
  d |= uint64_t(1u) << 16;
  d |= uint64_t(64u) << 32;
  d |= uint64_t(1u) << 46;
  d |= uint64_t(2u) << 61;
  return d;
}

constexpr uint32_t make_idesc_bf16(int M_mma, int N_mma) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(N_mma >> 3) << 17) | (uint32_t(M_mma >> 4) << 24);
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra LAB_WAIT;\n\t}"
      ::"r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void tcgen05_mma_bf16(
    uint32_t taddr, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t enable_d) {
  uint32_t z = 0u;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t}"
      ::"r"(taddr), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(enable_d),
        "r"(z), "r"(z), "r"(z), "r"(z)
      : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint64_t* mbar) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void tmem_ld_32x32b_x16(float (&dst)[16], uint32_t taddr) {
  uint32_t* u = reinterpret_cast<uint32_t*>(dst);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]), "=r"(u[4]), "=r"(u[5]), "=r"(u[6]), "=r"(u[7]),
        "=r"(u[8]), "=r"(u[9]), "=r"(u[10]), "=r"(u[11]), "=r"(u[12]), "=r"(u[13]), "=r"(u[14]), "=r"(u[15])
      : "r"(taddr)
      : "memory");
}

struct Params {
  const __nv_bfloat16* x0;
  const __nv_bfloat16* x1;
  const __nv_bfloat16* x2;
  long long ldx;
  int M;
  int rb1, rb2, rb3;
  long long roff1, roff2;
  const uint8_t* W;
  int N, K;
  void* out;
  long long ldo;
  int f32;
  const int* cert_state;
  int cert_max_sparse;
};

template <int BN, bool F32_OUT>
__global__ void __launch_bounds__(kThreads, 1) k_bf16x_tcgen05_v9(const Params p) {
  if (p.cert_state != nullptr) {
    if (p.cert_max_sparse == 0) {
      if (p.cert_state[0] == 0) return;
    } else {
      if (p.cert_state[2] != 0 && p.cert_state[3] <= p.cert_max_sparse) return;
    }
  }
  constexpr int kSlabBytesB = BN * kSlabK * 2;
  constexpr int kSA = kSlabs * kSlabBytesA;
  constexpr int kSB = kSlabs * kSlabBytesB;
  constexpr int kStageBytes = kSA + kSB;
  constexpr uint32_t kTmemCols = (BN < 32) ? 32u : (uint32_t)BN;
  constexpr uint32_t kIdesc = make_idesc_bf16(kBM, BN);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* mbar_mma = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint32_t* s_taddr_ptr = reinterpret_cast<uint32_t*>(mbar_mma + kStages);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slab = warp >> 3;   // 0..2
  const int wloc = warp & 7;    // 0..7
  const int tid_loc = tid & 255;
  const int g = lane >> 2;
  const int t = lane & 3;

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_taddr_ptr))), "r"(kTmemCols)
                 : "memory");
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) mbar_init(&mbar_mma[s], 1);
    }
  }
  __syncthreads();
  const uint32_t taddr = *s_taddr_ptr;

  const int M = p.M, N = p.N, K = p.K;
  const int P = K / kStepK;
  const int NS = K / kSlabK;
  const int NB = (NS + kSlabs - 1) / kSlabs;
  const int ntiles = N / 8;
  const int num_nblk = (N + kBM - 1) / kBM;

  const size_t T = (size_t)ntiles * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(p.W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint8_t* W_sm = p.W + 8 * lane;
  const uint8_t* W_exp = p.W + T * 256 + 4 * lane;
  const uint32_t* W_hdr = reinterpret_cast<const uint32_t*>(p.W + T * 384);

  const int r0 = wloc * 16 + g;
  const int r1 = r0 + 8;
  const int sw0_0 = (t ^ (r0 & 7)) * 16;
  const int sw0_1 = ((4 + t) ^ (r0 & 7)) * 16;
  const int sw1_0 = (t ^ (r1 & 7)) * 16;
  const int sw1_1 = ((4 + t) ^ (r1 & 7)) * 16;

  uint32_t mma_phase[kStages] = {0, 0};

  for (int nblk = blockIdx.x; nblk < num_nblk; nblk += gridDim.x) {
    const int n_cta = nblk * kBM;
    const int src = (n_cta >= p.rb1 && n_cta < p.rb2) ? 1 : (n_cta >= p.rb2 && n_cta < p.rb3) ? 2 : 0;
    const __nv_bfloat16* __restrict__ xs = src == 1 ? p.x1 : src == 2 ? p.x2 : p.x0;
    const long long roff = src == 1 ? p.roff1 : src == 2 ? p.roff2 : 0;

    const int nt0 = nblk * 16 + wloc * 2;
    const bool v0 = nt0 < ntiles;
    const bool v1 = (nt0 + 1) < ntiles;
    const size_t ti0 = (size_t)(v0 ? nt0 : 0) * P;
    const size_t ti1 = (size_t)(v1 ? (nt0 + 1) : 0) * P;

    const uint8_t* wptr0 = W_sm + ti0 * 256;
    const uint8_t* eptr0 = W_exp + ti0 * 128;
    const uint32_t* hptr0 = W_hdr + ti0;
    const uint8_t* wptr1 = W_sm + ti1 * 256;
    const uint8_t* eptr1 = W_exp + ti1 * 128;
    const uint32_t* hptr1 = W_hdr + ti1;

    uint32_t h0[4], h1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ps = lane + 32 * j;
      h0[j] = (v0 && ps < P) ? __ldg(hptr0 + ps) : 0u;
      h1[j] = (v1 && ps < P) ? __ldg(hptr1 + ps) : 0u;
    }
    auto get_h0 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h0[0] : (j == 1) ? h0[1] : (j == 2) ? h0[2] : h0[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto get_h1 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h1[0] : (j == 1) ? h1[1] : (j == 2) ? h1[2] : h1[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto load_w = [&](int s_idx, uint4& w00, uint4& w01, uint4& w10, uint4& w11,
                      uint32_t& hh00, uint32_t& hh01, uint32_t& hh10, uint32_t& hh11) {
      if (s_idx >= NS) {
        hh00 = hh01 = hh10 = hh11 = 0x80000000u;
        w00 = w01 = w10 = w11 = make_uint4(0, 0, 0, 0);
        return;
      }
      const int ps0 = s_idx * 2;
      const int ps1 = ps0 + 1;
      if (v0) {
        hh00 = get_h0(ps0);
        hh01 = get_h0(ps1);
        w00 = ldg_bf16x(hh00, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh00 * 512),
                        wptr0 + (size_t)ps0 * 256, eptr0 + (size_t)ps0 * 128);
        w01 = ldg_bf16x(hh01, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh01 * 512),
                        wptr0 + (size_t)ps1 * 256, eptr0 + (size_t)ps1 * 128);
      } else {
        hh00 = hh01 = 0x80000000u;
        w00 = w01 = make_uint4(0, 0, 0, 0);
      }
      if (v1) {
        hh10 = get_h1(ps0);
        hh11 = get_h1(ps1);
        w10 = ldg_bf16x(hh10, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh10 * 512),
                        wptr1 + (size_t)ps0 * 256, eptr1 + (size_t)ps0 * 128);
        w11 = ldg_bf16x(hh11, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh11 * 512),
                        wptr1 + (size_t)ps1 * 256, eptr1 + (size_t)ps1 * 128);
      } else {
        hh10 = hh11 = 0x80000000u;
        w10 = w11 = make_uint4(0, 0, 0, 0);
      }
    };

    uint4 wcur00, wcur01, wcur10, wcur11;
    uint32_t hcur00, hcur01, hcur10, hcur11;
    if (NB > 0) {
      load_w(slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);
    }

    for (int iter = 0; iter < NB; ++iter) {
      const int st = iter & 1;
      uint8_t* sA = smem + st * kStageBytes;
      uint8_t* sB = sA + kSA;

      if (iter >= kStages) {
        mbar_wait(&mbar_mma[st], mma_phase[st]);
        mma_phase[st] ^= 1u;
      }

      const int s_idx = iter * kSlabs + slab;
      if (s_idx < NS) {
        uint8_t* sB_slab = sB + slab * kSlabBytesB;
        const __nv_bfloat16* x_base = xs + (size_t)s_idx * kSlabK;
        constexpr int kChunksB = BN * 8;
#pragma unroll
        for (int c = tid_loc; c < kChunksB; c += 256) {
          const int r = c >> 3;
          const int ch = c & 7;
          const bool live = r < M;
          cp_async16_zfill(sB_slab + r * 128 + ((ch ^ (r & 7)) * 16),
                           x_base + (size_t)(live ? r : 0) * p.ldx + ch * 8, live);
        }
      }
      cp_async_commit();

      uint8_t* sA_slab = sA + slab * kSlabBytesA;
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_0) =
          ((int32_t)hcur00 < 0) ? wcur00 : bf16x_dec(wcur00.x, wcur00.y, wcur00.z, hcur00);
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_1) =
          ((int32_t)hcur01 < 0) ? wcur01 : bf16x_dec(wcur01.x, wcur01.y, wcur01.z, hcur01);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_0) =
          ((int32_t)hcur10 < 0) ? wcur10 : bf16x_dec(wcur10.x, wcur10.y, wcur10.z, hcur10);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_1) =
          ((int32_t)hcur11 < 0) ? wcur11 : bf16x_dec(wcur11.x, wcur11.y, wcur11.z, hcur11);

      if (iter + 1 < NB) {
        load_w((iter + 1) * kSlabs + slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);
      }

      cp_async_wait0();
      __syncthreads();

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (tid == 0) {
        const uint32_t base_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
        const uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
#pragma unroll
        for (int sl = 0; sl < kSlabs; ++sl) {
          if (iter * kSlabs + sl < NS) {
            const uint32_t ba = base_a0 + sl * kSlabBytesA;
            const uint32_t bb = base_b0 + sl * kSlabBytesB;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t enable_d = (iter == 0 && sl == 0 && ks == 0) ? 0u : 1u;
              tcgen05_mma_bf16(taddr, make_smem_desc_128b(ba + ks * 32),
                               make_smem_desc_128b(bb + ks * 32), kIdesc, enable_d);
            }
          }
        }
        tcgen05_commit(&mbar_mma[st]);
      }
    }

    if (NB > 0) {
      const int drain = min(NB, kStages);
      for (int d = 0; d < drain; ++d) {
        const int ds = (NB - 1 - d) & 1;
        mbar_wait(&mbar_mma[ds], mma_phase[ds]);
        mma_phase[ds] ^= 1u;
      }
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    __syncthreads();

    float* smem_epi = reinterpret_cast<float*>(smem);
    constexpr int kEpiStride = kBM + 4;
    const uint32_t taddr_w = taddr + ((uint32_t)(warp * 32) << 16);

#pragma unroll
    for (int m0 = 0; m0 < BN; m0 += 16) {
      if (m0 >= M) break;
      if (warp < 4) {
        float acc16[16];
        tmem_ld_32x32b_x16(acc16, taddr_w + (uint32_t)m0);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int mi = 0; mi < 16; ++mi) smem_epi[mi * kEpiStride + tid] = acc16[mi];
      }
      __syncthreads();

      if (tid < 256) {
        const int m_lim = min(16, M - m0);
        const int c_n = tid & 127;
        const int row_half = tid >> 7;
        const int n_col = n_cta + c_n;
        if (n_col < N) {
          if constexpr (F32_OUT) {
            float* dst = reinterpret_cast<float*>(p.out) + (roff + m0) * p.ldo + n_col;
            for (int mi = row_half; mi < m_lim; mi += 2) dst[mi * p.ldo] = smem_epi[mi * kEpiStride + c_n];
          } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.out) + (roff + m0) * p.ldo + n_col;
            for (int mi = row_half; mi < m_lim; mi += 2) {
              dst[mi * p.ldo] = __float2bfloat16_rn(smem_epi[mi * kEpiStride + c_n]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols) : "memory");
  }
}

// Non-blocking Stream-K v9: eliminates 20-SM wave-quantization waste on wo (18), qkvr_glob (26), qkvr_swa (68).
// ZERO spin-waiting: all gx=20 CTAs run 100% in parallel! Full nblks write directly to p.out;
// partial nblks write FP32 to L2-resident sk_buf[2*bid + (iter_lo==0 ? 1 : 0)], combined by a 3us epilogue kernel.
template <int BN, bool F32_OUT>
__global__ void __launch_bounds__(kThreads, 1) k_bf16x_tcgen05_v9_streamk(
    const Params p, float* __restrict__ sk_buf) {
  constexpr int kSlabBytesB = BN * kSlabK * 2;
  constexpr int kSA = kSlabs * kSlabBytesA;
  constexpr int kSB = kSlabs * kSlabBytesB;
  constexpr int kStageBytes = kSA + kSB;
  constexpr uint32_t kTmemCols = (BN < 32) ? 32u : (uint32_t)BN;
  constexpr uint32_t kIdesc = make_idesc_bf16(kBM, BN);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* mbar_mma = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint32_t* s_taddr_ptr = reinterpret_cast<uint32_t*>(mbar_mma + kStages);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slab = warp >> 3;   // 0..2
  const int wloc = warp & 7;    // 0..7
  const int tid_loc = tid & 255;
  const int g = lane >> 2;
  const int t = lane & 3;

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_taddr_ptr))), "r"(kTmemCols)
                 : "memory");
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) mbar_init(&mbar_mma[s], 1);
    }
  }
  __syncthreads();
  const uint32_t taddr = *s_taddr_ptr;

  const int M = p.M, N = p.N, K = p.K;
  const int P = K / kStepK;
  const int NS = K / kSlabK;
  const int NB = (NS + kSlabs - 1) / kSlabs;
  const int ntiles = N / 8;
  const int num_nblk = (N + kBM - 1) / kBM;
  const int total_iters = num_nblk * NB;
  const int gx = gridDim.x;
  const int bid = blockIdx.x;
  const int base = total_iters / gx;
  const int rem = total_iters % gx;
  const int g_start = bid * base + min(bid, rem);
  const int g_end = g_start + base + (bid < rem ? 1 : 0);

  const size_t T = (size_t)ntiles * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(p.W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint8_t* W_sm = p.W + 8 * lane;
  const uint8_t* W_exp = p.W + T * 256 + 4 * lane;
  const uint32_t* W_hdr = reinterpret_cast<const uint32_t*>(p.W + T * 384);

  const int r0 = wloc * 16 + g;
  const int r1 = r0 + 8;
  const int sw0_0 = (t ^ (r0 & 7)) * 16;
  const int sw0_1 = ((4 + t) ^ (r0 & 7)) * 16;
  const int sw1_0 = (t ^ (r1 & 7)) * 16;
  const int sw1_1 = ((4 + t) ^ (r1 & 7)) * 16;

  uint32_t mma_phase[kStages] = {0, 0};

  int cur = g_start;
  while (cur < g_end) {
    const int nblk = cur / NB;
    const int iter_lo = cur - nblk * NB;
    const int iter_hi = min(NB, iter_lo + (g_end - cur));
    const int chunk_nb = iter_hi - iter_lo;
    cur += chunk_nb;

    const int n_cta = nblk * kBM;
    const int src = (n_cta >= p.rb1 && n_cta < p.rb2) ? 1 : (n_cta >= p.rb2 && n_cta < p.rb3) ? 2 : 0;
    const __nv_bfloat16* __restrict__ xs = src == 1 ? p.x1 : src == 2 ? p.x2 : p.x0;
    const long long roff = src == 1 ? p.roff1 : src == 2 ? p.roff2 : 0;

    const int nt0 = nblk * 16 + wloc * 2;
    const bool v0 = nt0 < ntiles;
    const bool v1 = (nt0 + 1) < ntiles;
    const size_t ti0 = (size_t)(v0 ? nt0 : 0) * P;
    const size_t ti1 = (size_t)(v1 ? (nt0 + 1) : 0) * P;

    const uint8_t* wptr0 = W_sm + ti0 * 256;
    const uint8_t* eptr0 = W_exp + ti0 * 128;
    const uint32_t* hptr0 = W_hdr + ti0;
    const uint8_t* wptr1 = W_sm + ti1 * 256;
    const uint8_t* eptr1 = W_exp + ti1 * 128;
    const uint32_t* hptr1 = W_hdr + ti1;

    uint32_t h0[4], h1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ps = lane + 32 * j;
      h0[j] = (v0 && ps < P) ? __ldg(hptr0 + ps) : 0u;
      h1[j] = (v1 && ps < P) ? __ldg(hptr1 + ps) : 0u;
    }
    auto get_h0 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h0[0] : (j == 1) ? h0[1] : (j == 2) ? h0[2] : h0[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto get_h1 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h1[0] : (j == 1) ? h1[1] : (j == 2) ? h1[2] : h1[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto load_w = [&](int s_idx, uint4& w00, uint4& w01, uint4& w10, uint4& w11,
                      uint32_t& hh00, uint32_t& hh01, uint32_t& hh10, uint32_t& hh11) {
      if (s_idx >= NS) {
        hh00 = hh01 = hh10 = hh11 = 0x80000000u;
        w00 = w01 = w10 = w11 = make_uint4(0, 0, 0, 0);
        return;
      }
      const int ps0 = s_idx * 2;
      const int ps1 = ps0 + 1;
      if (v0) {
        hh00 = get_h0(ps0);
        hh01 = get_h0(ps1);
        w00 = ldg_bf16x(hh00, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh00 * 512),
                        wptr0 + (size_t)ps0 * 256, eptr0 + (size_t)ps0 * 128);
        w01 = ldg_bf16x(hh01, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh01 * 512),
                        wptr0 + (size_t)ps1 * 256, eptr0 + (size_t)ps1 * 128);
      } else {
        hh00 = hh01 = 0x80000000u;
        w00 = w01 = make_uint4(0, 0, 0, 0);
      }
      if (v1) {
        hh10 = get_h1(ps0);
        hh11 = get_h1(ps1);
        w10 = ldg_bf16x(hh10, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh10 * 512),
                        wptr1 + (size_t)ps0 * 256, eptr1 + (size_t)ps0 * 128);
        w11 = ldg_bf16x(hh11, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh11 * 512),
                        wptr1 + (size_t)ps1 * 256, eptr1 + (size_t)ps1 * 128);
      } else {
        hh10 = hh11 = 0x80000000u;
        w10 = w11 = make_uint4(0, 0, 0, 0);
      }
    };

    uint4 wcur00, wcur01, wcur10, wcur11;
    uint32_t hcur00, hcur01, hcur10, hcur11;
    load_w(iter_lo * kSlabs + slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);

    for (int local_it = 0; local_it < chunk_nb; ++local_it) {
      const int iter = iter_lo + local_it;
      const int st = local_it & 1;
      uint8_t* sA = smem + st * kStageBytes;
      uint8_t* sB = sA + kSA;

      if (local_it >= kStages) {
        mbar_wait(&mbar_mma[st], mma_phase[st]);
        mma_phase[st] ^= 1u;
      }

      const int s_idx = iter * kSlabs + slab;
      if (s_idx < NS) {
        uint8_t* sB_slab = sB + slab * kSlabBytesB;
        const __nv_bfloat16* x_base = xs + (size_t)s_idx * kSlabK;
        constexpr int kChunksB = BN * 8;
#pragma unroll
        for (int c = tid_loc; c < kChunksB; c += 256) {
          const int r = c >> 3;
          const int ch = c & 7;
          const bool live = r < M;
          cp_async16_zfill(sB_slab + r * 128 + ((ch ^ (r & 7)) * 16),
                           x_base + (size_t)(live ? r : 0) * p.ldx + ch * 8, live);
        }
      }
      cp_async_commit();

      uint8_t* sA_slab = sA + slab * kSlabBytesA;
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_0) =
          ((int32_t)hcur00 < 0) ? wcur00 : bf16x_dec(wcur00.x, wcur00.y, wcur00.z, hcur00);
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_1) =
          ((int32_t)hcur01 < 0) ? wcur01 : bf16x_dec(wcur01.x, wcur01.y, wcur01.z, hcur01);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_0) =
          ((int32_t)hcur10 < 0) ? wcur10 : bf16x_dec(wcur10.x, wcur10.y, wcur10.z, hcur10);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_1) =
          ((int32_t)hcur11 < 0) ? wcur11 : bf16x_dec(wcur11.x, wcur11.y, wcur11.z, hcur11);

      if (local_it + 1 < chunk_nb) {
        load_w((iter + 1) * kSlabs + slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);
      }

      cp_async_wait0();
      __syncthreads();

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (tid == 0) {
        const uint32_t base_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
        const uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
#pragma unroll
        for (int sl = 0; sl < kSlabs; ++sl) {
          if (iter * kSlabs + sl < NS) {
            const uint32_t ba = base_a0 + sl * kSlabBytesA;
            const uint32_t bb = base_b0 + sl * kSlabBytesB;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t enable_d = (local_it == 0 && sl == 0 && ks == 0) ? 0u : 1u;
              tcgen05_mma_bf16(taddr, make_smem_desc_128b(ba + ks * 32),
                               make_smem_desc_128b(bb + ks * 32), kIdesc, enable_d);
            }
          }
        }
        tcgen05_commit(&mbar_mma[st]);
      }
    }

    const int drain = min(chunk_nb, kStages);
    for (int d = 0; d < drain; ++d) {
      const int ds = (chunk_nb - 1 - d) & 1;
      mbar_wait(&mbar_mma[ds], mma_phase[ds]);
      mma_phase[ds] ^= 1u;
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    __syncthreads();

    const bool is_full = (iter_lo == 0 && iter_hi == NB);
    const int slot = (bid << 1) + (iter_lo == 0 ? 1 : 0);
    float* tile_buf = sk_buf + (size_t)slot * (128 * kBM);

    float* smem_epi = reinterpret_cast<float*>(smem);
    constexpr int kEpiStride = kBM + 4;
    const uint32_t taddr_w = taddr + ((uint32_t)(warp * 32) << 16);

#pragma unroll
    for (int m0 = 0; m0 < BN; m0 += 16) {
      if (m0 >= M) break;
      if (warp < 4) {
        float acc16[16];
        tmem_ld_32x32b_x16(acc16, taddr_w + (uint32_t)m0);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int mi = 0; mi < 16; ++mi) smem_epi[mi * kEpiStride + tid] = acc16[mi];
      }
      __syncthreads();

      if (tid < 256) {
        const int m_lim = min(16, M - m0);
        const int c_n = tid & 127;
        const int row_half = tid >> 7;
        const int n_col = n_cta + c_n;
        if (n_col < N) {
          if (is_full) {
            if constexpr (F32_OUT) {
              float* dst = reinterpret_cast<float*>(p.out) + (roff + m0) * p.ldo + n_col;
              for (int mi = row_half; mi < m_lim; mi += 2) dst[mi * p.ldo] = smem_epi[mi * kEpiStride + c_n];
            } else {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.out) + (roff + m0) * p.ldo + n_col;
              for (int mi = row_half; mi < m_lim; mi += 2) {
                dst[mi * p.ldo] = __float2bfloat16_rn(smem_epi[mi * kEpiStride + c_n]);
              }
            }
          } else {
            float* bptr = tile_buf + m0 * kBM + c_n;
            for (int mi = row_half; mi < m_lim; mi += 2) {
              bptr[mi * kBM] = smem_epi[mi * kEpiStride + c_n];
            }
          }
        }
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols) : "memory");
  }
}

__device__ __forceinline__ int cta_of_iter(int idx, int base, int rem) {
  const int cut = rem * (base + 1);
  if (idx < cut) return idx / (base + 1);
  return rem + (idx - cut) / base;
}

template <bool F32_OUT>
__global__ void __launch_bounds__(256) k_streamk_combine(
    const Params p, const float* __restrict__ sk_buf, int gx, int NB) {
  const int nblk = blockIdx.x;
  const int num_nblk = (p.N + kBM - 1) / kBM;
  const int total_iters = num_nblk * NB;
  const int base = total_iters / gx;
  const int rem = total_iters % gx;
  const int b0 = cta_of_iter(nblk * NB, base, rem);
  const int b1 = cta_of_iter((nblk + 1) * NB - 1, base, rem);
  if (b0 == b1) return;

  // 256 threads = 8 rows x 32 lanes (each lane combines 4 contiguous columns with float4 loads & uint2/float4 stores!)
  const int tid = threadIdx.x;
  const int row_in_blk = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.y * 8 + row_in_blk;
  if (m >= p.M) return;

  const int n_cta = nblk * kBM;
  const int c4 = lane << 2;
  const int n_col = n_cta + c4;
  if (n_col >= p.N) return;

  const int src = (n_cta >= p.rb1 && n_cta < p.rb2) ? 1 : (n_cta >= p.rb2 && n_cta < p.rb3) ? 2 : 0;
  const long long roff = src == 1 ? p.roff1 : src == 2 ? p.roff2 : 0;

  float4 acc = *reinterpret_cast<const float4*>(sk_buf + (size_t)((b0 << 1) + 1) * (128 * kBM) + m * kBM + c4);
  for (int b = b0 + 1; b <= b1; ++b) {
    const float4 v = *reinterpret_cast<const float4*>(sk_buf + (size_t)(b << 1) * (128 * kBM) + m * kBM + c4);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  const bool full4 = (n_col + 4 <= p.N);
  if constexpr (F32_OUT) {
    float* dst = reinterpret_cast<float*>(p.out) + (roff + m) * p.ldo + n_col;
    if (full4 && (((uintptr_t)dst & 15) == 0)) {
      *reinterpret_cast<float4*>(dst) = acc;
    } else {
      if (n_col + 0 < p.N) dst[0] = acc.x;
      if (n_col + 1 < p.N) dst[1] = acc.y;
      if (n_col + 2 < p.N) dst[2] = acc.z;
      if (n_col + 3 < p.N) dst[3] = acc.w;
    }
  } else {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.out) + (roff + m) * p.ldo + n_col;
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(acc.z, acc.w);
    if (full4 && (((uintptr_t)dst & 7) == 0)) {
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&h0);
      packed.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(dst) = packed;
    } else {
      if (n_col + 0 < p.N) dst[0] = h0.x;
      if (n_col + 1 < p.N) dst[1] = h0.y;
      if (n_col + 2 < p.N) dst[2] = h1.x;
      if (n_col + 3 < p.N) dst[3] = h1.y;
    }
  }
}

struct SkWorkspace {
  torch::Tensor buf;
  int dev = -1;
};

static SkWorkspace& get_sk_workspace(const torch::Device& dev) {
  static SkWorkspace ws;
  int idx = dev.has_index() ? dev.index() : 0;
  if (ws.dev != idx || !ws.buf.defined()) {
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    ws.buf = torch::empty({64, 128, 128}, opts_f);
    ws.dev = idx;
  }
  return ws;
}

void init_streamk_workspace(const torch::Tensor& ref) {
  get_sk_workspace(ref.device());
}

template <int BN, bool F32_OUT>
void launch_one_streamk(const Params& p, int max_ctas, const torch::Device& dev, cudaStream_t st) {
  constexpr size_t kSmem = kStages * kSlabs * (kSlabBytesA + BN * kSlabK * 2) + 128;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9_streamk<BN, F32_OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9_streamk<BN, F32_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  auto& ws = get_sk_workspace(dev);
  const int num_nblk = (p.N + kBM - 1) / kBM;
  const int NB = ((p.K / kSlabK) + kSlabs - 1) / kSlabs;
  k_bf16x_tcgen05_v9_streamk<BN, F32_OUT><<<dim3(max_ctas, 1, 1), kThreads, kSmem, st>>>(
      p, ws.buf.data_ptr<float>());
  k_streamk_combine<F32_OUT><<<dim3(num_nblk, (p.M + 7) / 8, 1), 256, 0, st>>>(
      p, ws.buf.data_ptr<float>(), max_ctas, NB);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BN, bool F32_OUT>
void launch_one(const Params& p, int max_ctas, cudaStream_t st) {
  constexpr size_t kSmem = kStages * kSlabs * (kSlabBytesA + BN * kSlabK * 2) + 128;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9<BN, F32_OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9<BN, F32_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  const int num_nblk = (p.N + kBM - 1) / kBM;
  const int gx = (max_ctas > 0) ? min(num_nblk, max_ctas) : num_nblk;
  k_bf16x_tcgen05_v9<BN, F32_OUT><<<dim3(gx, 1, 1), kThreads, kSmem, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm_bf16x(
    const torch::Tensor& x0, const torch::Tensor& x1, const torch::Tensor& x2,
    int64_t M, const torch::Tensor& packed_w, int64_t N, int64_t K,
    int64_t rb1, int64_t rb2, int64_t rb3, int64_t roff1, int64_t roff2,
    const torch::Tensor& out, int64_t max_ctas, bool use_streamk = true) {
  TORCH_CHECK(M >= 1 && M <= 128, "thor_bf16x: M=", M);
  TORCH_CHECK(N % 8 == 0 && K % 64 == 0 && K <= 4096, "thor_bf16x: N=", N, " K=", K);
  const c10::cuda::CUDAGuard guard(x0.device());
  Params p{};
  p.x0 = reinterpret_cast<const __nv_bfloat16*>(x0.data_ptr());
  p.x1 = reinterpret_cast<const __nv_bfloat16*>(x1.data_ptr());
  p.x2 = reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr());
  p.ldx = x0.stride(0);
  p.M = (int)M;
  p.rb1 = (int)rb1; p.rb2 = (int)rb2; p.rb3 = (int)rb3;
  p.roff1 = roff1; p.roff2 = roff2;
  p.W = packed_w.data_ptr<uint8_t>();
  p.N = (int)N; p.K = (int)K;
  p.out = out.data_ptr();
  p.ldo = out.stride(0);
  p.f32 = (out.scalar_type() == at::kFloat) ? 1 : 0;
  p.cert_state = nullptr;
  p.cert_max_sparse = 0;
  const auto st = at::cuda::getCurrentCUDAStream();

  const int num_nblk = ((int)N + kBM - 1) / kBM;
  const int ns = (int)K / kSlabK;
  const int nb = (ns + kSlabs - 1) / kSlabs;
  const int gx = (int)max_ctas;
  const bool do_sk = use_streamk && gx > 1 && gx <= 32 && num_nblk > gx && num_nblk <= 128 && (num_nblk % gx != 0) && (num_nblk * nb >= gx);
  if (do_sk) {
    if (M <= 16)      { if (p.f32) launch_one_streamk<16, true>(p, gx, x0.device(), st); else launch_one_streamk<16, false>(p, gx, x0.device(), st); }
    else if (M <= 32) { if (p.f32) launch_one_streamk<32, true>(p, gx, x0.device(), st); else launch_one_streamk<32, false>(p, gx, x0.device(), st); }
    else if (M <= 64) { if (p.f32) launch_one_streamk<64, true>(p, gx, x0.device(), st); else launch_one_streamk<64, false>(p, gx, x0.device(), st); }
    else              { if (p.f32) launch_one_streamk<128, true>(p, gx, x0.device(), st); else launch_one_streamk<128, false>(p, gx, x0.device(), st); }
    return;
  }

  if (M <= 16)      { if (p.f32) launch_one<16, true>(p, (int)max_ctas, st); else launch_one<16, false>(p, (int)max_ctas, st); }
  else if (M <= 32) { if (p.f32) launch_one<32, true>(p, (int)max_ctas, st); else launch_one<32, false>(p, (int)max_ctas, st); }
  else if (M <= 64) { if (p.f32) launch_one<64, true>(p, (int)max_ctas, st); else launch_one<64, false>(p, (int)max_ctas, st); }
  else              { if (p.f32) launch_one<128, true>(p, (int)max_ctas, st); else launch_one<128, false>(p, (int)max_ctas, st); }
}

template <int BN>
__global__ void __launch_bounds__(kThreads, 1) k_bf16x_tcgen05_v9_argmax(
    const Params p, int v_real, float cap, float* __restrict__ partial_v, int* __restrict__ partial_i) {
  constexpr int kSlabBytesB = BN * kSlabK * 2;
  constexpr int kSA = kSlabs * kSlabBytesA;
  constexpr int kSB = kSlabs * kSlabBytesB;
  constexpr int kStageBytes = kSA + kSB;
  constexpr uint32_t kTmemCols = (BN < 32) ? 32u : (uint32_t)BN;
  constexpr uint32_t kIdesc = make_idesc_bf16(kBM, BN);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* mbar_mma = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint32_t* s_taddr_ptr = reinterpret_cast<uint32_t*>(mbar_mma + kStages);
  float* s_best_v = reinterpret_cast<float*>(smem + kStages * kStageBytes + 128);
  int* s_best_i = reinterpret_cast<int*>(s_best_v + BN);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slab = warp >> 3;
  const int wloc = warp & 7;
  const int tid_loc = tid & 255;
  const int g = lane >> 2;
  const int t = lane & 3;
  const float neg_inf = -__int_as_float(0x7f800000);
  const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_taddr_ptr))), "r"(kTmemCols)
                 : "memory");
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) mbar_init(&mbar_mma[s], 1);
    }
  }
  if (tid < BN) {
    s_best_v[tid] = neg_inf;
    s_best_i[tid] = INT32_MAX;
  }
  __syncthreads();
  const uint32_t taddr = *s_taddr_ptr;

  const int M = p.M, N = p.N, K = p.K;
  const int P = K / kStepK;
  const int NS = K / kSlabK;
  const int NB = (NS + kSlabs - 1) / kSlabs;
  const int ntiles = N / 8;
  const int num_nblk = (v_real + kBM - 1) / kBM;

  const size_t T = (size_t)ntiles * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(p.W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint8_t* W_sm = p.W + 8 * lane;
  const uint8_t* W_exp = p.W + T * 256 + 4 * lane;
  const uint32_t* W_hdr = reinterpret_cast<const uint32_t*>(p.W + T * 384);

  const int r0 = wloc * 16 + g;
  const int r1 = r0 + 8;
  const int sw0_0 = (t ^ (r0 & 7)) * 16;
  const int sw0_1 = ((4 + t) ^ (r0 & 7)) * 16;
  const int sw1_0 = (t ^ (r1 & 7)) * 16;
  const int sw1_1 = ((4 + t) ^ (r1 & 7)) * 16;

  uint32_t mma_phase[kStages] = {0, 0};

  for (int nblk = blockIdx.x; nblk < num_nblk; nblk += gridDim.x) {
    const int n_cta = nblk * kBM;
    const __nv_bfloat16* __restrict__ xs = p.x0;

    const int nt0 = nblk * 16 + wloc * 2;
    const bool v0 = nt0 < ntiles;
    const bool v1 = (nt0 + 1) < ntiles;
    const size_t ti0 = (size_t)(v0 ? nt0 : 0) * P;
    const size_t ti1 = (size_t)(v1 ? (nt0 + 1) : 0) * P;

    const uint8_t* wptr0 = W_sm + ti0 * 256;
    const uint8_t* eptr0 = W_exp + ti0 * 128;
    const uint32_t* hptr0 = W_hdr + ti0;
    const uint8_t* wptr1 = W_sm + ti1 * 256;
    const uint8_t* eptr1 = W_exp + ti1 * 128;
    const uint32_t* hptr1 = W_hdr + ti1;

    uint32_t h0[4], h1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ps = lane + 32 * j;
      h0[j] = (v0 && ps < P) ? __ldg(hptr0 + ps) : 0u;
      h1[j] = (v1 && ps < P) ? __ldg(hptr1 + ps) : 0u;
    }
    auto get_h0 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h0[0] : (j == 1) ? h0[1] : (j == 2) ? h0[2] : h0[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto get_h1 = [&](int ps) -> uint32_t {
      const int j = ps >> 5;
      const uint32_t v = (j == 0) ? h1[0] : (j == 1) ? h1[1] : (j == 2) ? h1[2] : h1[3];
      return __shfl_sync(0xffffffffu, v, ps & 31);
    };
    auto load_w = [&](int s_idx, uint4& w00, uint4& w01, uint4& w10, uint4& w11,
                      uint32_t& hh00, uint32_t& hh01, uint32_t& hh10, uint32_t& hh11) {
      if (s_idx >= NS) {
        hh00 = hh01 = hh10 = hh11 = 0x80000000u;
        w00 = w01 = w10 = w11 = make_uint4(0, 0, 0, 0);
        return;
      }
      const int ps0 = s_idx * 2;
      const int ps1 = ps0 + 1;
      if (v0) {
        hh00 = get_h0(ps0);
        hh01 = get_h0(ps1);
        w00 = ldg_bf16x(hh00, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh00 * 512),
                        wptr0 + (size_t)ps0 * 256, eptr0 + (size_t)ps0 * 128);
        w01 = ldg_bf16x(hh01, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh01 * 512),
                        wptr0 + (size_t)ps1 * 256, eptr0 + (size_t)ps1 * 128);
      } else {
        hh00 = hh01 = 0x80000000u;
        w00 = w01 = make_uint4(0, 0, 0, 0);
      }
      if (v1) {
        hh10 = get_h1(ps0);
        hh11 = get_h1(ps1);
        w10 = ldg_bf16x(hh10, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh10 * 512),
                        wptr1 + (size_t)ps0 * 256, eptr1 + (size_t)ps0 * 128);
        w11 = ldg_bf16x(hh11, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)hh11 * 512),
                        wptr1 + (size_t)ps1 * 256, eptr1 + (size_t)ps1 * 128);
      } else {
        hh10 = hh11 = 0x80000000u;
        w10 = w11 = make_uint4(0, 0, 0, 0);
      }
    };

    uint4 wcur00, wcur01, wcur10, wcur11;
    uint32_t hcur00, hcur01, hcur10, hcur11;
    if (NB > 0) {
      load_w(slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);
    }

    for (int iter = 0; iter < NB; ++iter) {
      const int st = iter & 1;
      uint8_t* sA = smem + st * kStageBytes;
      uint8_t* sB = sA + kSA;

      if (iter >= kStages) {
        mbar_wait(&mbar_mma[st], mma_phase[st]);
        mma_phase[st] ^= 1u;
      }

      const int s_idx = iter * kSlabs + slab;
      if (s_idx < NS) {
        uint8_t* sB_slab = sB + slab * kSlabBytesB;
        const __nv_bfloat16* x_base = xs + (size_t)s_idx * kSlabK;
        constexpr int kChunksB = BN * 8;
#pragma unroll
        for (int c = tid_loc; c < kChunksB; c += 256) {
          const int r = c >> 3;
          const int ch = c & 7;
          const bool live = r < M;
          cp_async16_zfill(sB_slab + r * 128 + ((ch ^ (r & 7)) * 16),
                           x_base + (size_t)(live ? r : 0) * p.ldx + ch * 8, live);
        }
      }
      cp_async_commit();

      uint8_t* sA_slab = sA + slab * kSlabBytesA;
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_0) =
          ((int32_t)hcur00 < 0) ? wcur00 : bf16x_dec(wcur00.x, wcur00.y, wcur00.z, hcur00);
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_1) =
          ((int32_t)hcur01 < 0) ? wcur01 : bf16x_dec(wcur01.x, wcur01.y, wcur01.z, hcur01);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_0) =
          ((int32_t)hcur10 < 0) ? wcur10 : bf16x_dec(wcur10.x, wcur10.y, wcur10.z, hcur10);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_1) =
          ((int32_t)hcur11 < 0) ? wcur11 : bf16x_dec(wcur11.x, wcur11.y, wcur11.z, hcur11);

      if (iter + 1 < NB) {
        load_w((iter + 1) * kSlabs + slab, wcur00, wcur01, wcur10, wcur11, hcur00, hcur01, hcur10, hcur11);
      }

      cp_async_wait0();
      __syncthreads();

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (tid == 0) {
        const uint32_t base_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
        const uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
#pragma unroll
        for (int sl = 0; sl < kSlabs; ++sl) {
          if (iter * kSlabs + sl < NS) {
            const uint32_t ba = base_a0 + sl * kSlabBytesA;
            const uint32_t bb = base_b0 + sl * kSlabBytesB;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t enable_d = (iter == 0 && sl == 0 && ks == 0) ? 0u : 1u;
              tcgen05_mma_bf16(taddr, make_smem_desc_128b(ba + ks * 32),
                               make_smem_desc_128b(bb + ks * 32), kIdesc, enable_d);
            }
          }
        }
        tcgen05_commit(&mbar_mma[st]);
      }
    }

    if (NB > 0) {
      const int drain = min(NB, kStages);
      for (int d = 0; d < drain; ++d) {
        const int ds = (NB - 1 - d) & 1;
        mbar_wait(&mbar_mma[ds], mma_phase[ds]);
        mma_phase[ds] ^= 1u;
      }
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    __syncthreads();

    float* smem_epi = reinterpret_cast<float*>(smem);
    constexpr int kEpiStride = kBM + 4;
    const uint32_t taddr_w = taddr + ((uint32_t)(warp * 32) << 16);

#pragma unroll
    for (int m0 = 0; m0 < BN; m0 += 16) {
      if (m0 >= M) break;
      if (warp < 4) {
        float acc16[16];
        tmem_ld_32x32b_x16(acc16, taddr_w + (uint32_t)m0);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int mi = 0; mi < 16; ++mi) smem_epi[mi * kEpiStride + tid] = acc16[mi];
      }
      __syncthreads();

      const int m_lim = min(16, M - m0);
      if (warp < m_lim) {
        const int mi = warp;
        float bv = neg_inf;
        int bi = INT32_MAX;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c = lane + k * 32;
          const int n_col = n_cta + c;
          if (n_col < v_real) {
            float v = smem_epi[mi * kEpiStride + c];
            if (cap > 0.0f) v = cap * tanhf(v * inv_cap);
            if (v > bv || (v == bv && n_col < bi)) {
              bv = v;
              bi = n_col;
            }
          }
        }
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, s);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          const int row_m = m0 + mi;
          const float cur_v = s_best_v[row_m];
          const int cur_i = s_best_i[row_m];
          if (bv > cur_v || (bv == cur_v && bi < cur_i)) {
            s_best_v[row_m] = bv;
            s_best_i[row_m] = bi;
          }
        }
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (tid < M) {
    partial_v[blockIdx.x * M + tid] = s_best_v[tid];
    partial_i[blockIdx.x * M + tid] = s_best_i[tid];
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols) : "memory");
  }
}

__global__ void __launch_bounds__(32) k_bf16x_argmax_reduce(
    const float* __restrict__ partial_v, const int* __restrict__ partial_i,
    int64_t* __restrict__ out_ids, int gx, int M) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  float bv = -__int_as_float(0x7f800000);
  int bi = INT32_MAX;
  for (int b = lane; b < gx; b += 32) {
    const float v = partial_v[b * M + row];
    const int idx = partial_i[b * M + row];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, s);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) out_ids[row] = (int64_t)bi;
}

template <int BN>
void launch_one_argmax(
    const Params& p, int v_real, float cap, float* pv, int* pi, int64_t* out_ids, int max_ctas, cudaStream_t st) {
  constexpr size_t kSmem = kStages * kSlabs * (kSlabBytesA + BN * kSlabK * 2) + 128 + 1024;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9_argmax<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cudaFuncSetAttribute(k_bf16x_tcgen05_v9_argmax<BN>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  const int num_nblk = (v_real + kBM - 1) / kBM;
  const int gx = (max_ctas > 0) ? min(num_nblk, max_ctas) : num_nblk;
  k_bf16x_tcgen05_v9_argmax<BN><<<dim3(gx, 1, 1), kThreads, kSmem, st>>>(p, v_real, cap, pv, pi);
  k_bf16x_argmax_reduce<<<dim3(p.M, 1, 1), 32, 0, st>>>(pv, pi, out_ids, gx, p.M);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm_bf16x_argmax(
    const torch::Tensor& x, const torch::Tensor& packed_w, int64_t N, int64_t K,
    int64_t v_real, double cap, const torch::Tensor& partial_v, const torch::Tensor& partial_i,
    const torch::Tensor& out_ids, int64_t max_ctas) {
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= 128, "thor_bf16x_argmax: M=", M);
  TORCH_CHECK(N % 8 == 0 && K % 64 == 0 && K <= 4096, "thor_bf16x_argmax: N=", N, " K=", K);
  TORCH_CHECK(partial_v.numel() >= max_ctas * M && partial_i.numel() >= max_ctas * M, "thor_bf16x_argmax: partial too small");
  const c10::cuda::CUDAGuard guard(x.device());
  Params p{};
  p.x0 = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.x1 = p.x0;
  p.x2 = p.x0;
  p.ldx = x.stride(0);
  p.M = (int)M;
  p.rb1 = p.rb2 = p.rb3 = INT32_MAX;
  p.roff1 = p.roff2 = 0;
  p.W = packed_w.data_ptr<uint8_t>();
  p.N = (int)N; p.K = (int)K;
  p.out = nullptr;
  p.ldo = 0;
  p.f32 = 1;
  p.cert_state = nullptr;
  p.cert_max_sparse = 0;
  const auto st = at::cuda::getCurrentCUDAStream();
  float* pv = partial_v.data_ptr<float>();
  int* pi = partial_i.data_ptr<int>();
  int64_t* oi = out_ids.data_ptr<int64_t>();

  if (M <= 16)      launch_one_argmax<16>(p, (int)v_real, (float)cap, pv, pi, oi, (int)max_ctas, st);
  else if (M <= 32) launch_one_argmax<32>(p, (int)v_real, (float)cap, pv, pi, oi, (int)max_ctas, st);
  else if (M <= 64) launch_one_argmax<64>(p, (int)v_real, (float)cap, pv, pi, oi, (int)max_ctas, st);
  else              launch_one_argmax<128>(p, (int)v_real, (float)cap, pv, pi, oi, (int)max_ctas, st);
}

// =========================================================================
// Thor sm_110a tcgen05 6-bit Exact Certified Wide LM Head Screen (M=1..64)
// Reads 6-bit cert.q (347 MB = HALF of 12-bit bf16x!) at ~235-245 GB/s (~1.48 ms!),
// double-buffered TMEM + exact FP32 per-group sc_c scaling -> 100% bit-exact bounds!
// =========================================================================
__device__ __forceinline__ uint2 cert6_ldg64(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t cert6_ldg32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t cert6_six_pair(uint32_t nib, uint32_t hi, int p) {
  const uint32_t lo = (nib >> (4 * (p & 3))) & 0x000F000Fu;
  const uint32_t h2 = ((hi >> (2 * p)) & 0x00030003u) << 4;
  uint32_t v = lo | h2 | 0x43004300u;
  const __nv_bfloat162 off = __floats2bfloat162_rn(160.f, 160.f);
  __nv_bfloat162 r = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&v), off);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t cert6_six_pair_fma(uint32_t nib, uint32_t hi, int p, __nv_bfloat162 sc2, __nv_bfloat162 neg160_sc2) {
  const uint32_t lo = (nib >> (4 * (p & 3))) & 0x000F000Fu;
  const uint32_t h2 = ((hi >> (2 * p)) & 0x00030003u) << 4;
  uint32_t v = lo | h2 | 0x43004300u;
  __nv_bfloat162 r = __hfma2(*reinterpret_cast<__nv_bfloat162*>(&v), sc2, neg160_sc2);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint4 cert6_dec_lo_scaled(uint32_t nib, uint32_t wh, __nv_bfloat162 sc2, __nv_bfloat162 neg160_sc2) {
  return make_uint4(
      cert6_six_pair_fma(nib, wh, 0, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 1, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 2, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 3, sc2, neg160_sc2));
}
__device__ __forceinline__ uint4 cert6_dec_hi_scaled(uint32_t nib, uint32_t wh, __nv_bfloat162 sc2, __nv_bfloat162 neg160_sc2) {
  return make_uint4(
      cert6_six_pair_fma(nib, wh, 4, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 5, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 6, sc2, neg160_sc2),
      cert6_six_pair_fma(nib, wh, 7, sc2, neg160_sc2));
}

// Ultra-fast single-pass tcgen05 6-bit certified screen with contiguous Q_wide [num_nblk, 12, 3, 16, 384],
// contiguous sc_w [num_nblk, 12, 128], cross-nblk DRAM prefetch over epilogue, and single-load s_rad[128]!
template <int BN>
__global__ void __launch_bounds__(kThreads, 1) k_cert_wide_6bit_tcgen05(
    const __nv_bfloat16* __restrict__ x_comp,
    const int* __restrict__ d_n_live,
    const uint8_t* __restrict__ Q_wide,
    const uint16_t* __restrict__ sc_w,
    const float* __restrict__ radius_bf16,
    const float* __restrict__ xn_in,
    int V,
    int v_real,
    float* __restrict__ upper,
    float* __restrict__ partial_tm,
    float* __restrict__ partial_hm,
    int ncta,
    int* __restrict__ flags) {
  const int n_live = *d_n_live;
  if (n_live <= 0) return;

  constexpr int kSlabBytesB = BN * kSlabK * 2;
  constexpr int kSA = kSlabs * kSlabBytesA;
  constexpr int kSB = kSlabs * kSlabBytesB;
  constexpr int kStageBytes = kSA + kSB;
  constexpr uint32_t kTmemCols = (BN < 32) ? 32u : (uint32_t)BN;
  constexpr uint32_t kIdesc = make_idesc_bf16(kBM, BN);
  constexpr int kCertGroups = 12;
  constexpr int kCertTileBytes = 384;
  constexpr int kK = 2304;
  constexpr size_t kSlabQBytes = 16 * kCertTileBytes;           // 6,144 B
  constexpr size_t kIterQBytes = kSlabs * kSlabQBytes;          // 18,432 B
  constexpr size_t kNblkQBytes = kCertGroups * kIterQBytes;     // 221,184 B

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* mbar_mma = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint32_t* s_taddr_ptr = reinterpret_cast<uint32_t*>(mbar_mma + kStages);
  float* s_tm = reinterpret_cast<float*>(smem + kStages * kStageBytes + 128);
  float* s_hm = s_tm + BN;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slab = warp >> 3;   // 0..2
  const int wloc = warp & 7;    // 0..7
  const int tid_loc = tid & 255;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_taddr_ptr))), "r"(kTmemCols)
                 : "memory");
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) mbar_init(&mbar_mma[s], 1);
    }
  }
  if (tid < BN) {
    s_tm[tid] = -INFINITY;
    s_hm[tid] = -INFINITY;
  }
  __syncthreads();
  const uint32_t taddr = *s_taddr_ptr;
  const uint32_t taddr_w = taddr + ((uint32_t)(warp * 32) << 16);

  const int num_nblk = (V + kBM - 1) / kBM;

  const int r0 = wloc * 16 + g;
  const int r1 = r0 + 8;
  const int sw0_0 = ((2 * t) ^ (r0 & 7)) * 16;
  const int sw0_1 = ((2 * t + 1) ^ (r0 & 7)) * 16;
  const int sw1_0 = ((2 * t) ^ (r1 & 7)) * 16;
  const int sw1_1 = ((2 * t + 1) ^ (r1 & 7)) * 16;

  uint32_t mma_phase[kStages] = {0, 0};
  bool any_bad = false;
  __shared__ float s_up[16][8];
  __shared__ float s_rad[128];

  const size_t warp_q_off = (size_t)slab * kSlabQBytes + (size_t)(wloc * 2) * kCertTileBytes;
  const int warp_sc_off = wloc * 16 + g;

  auto load_q = [&](int nb, int iter_i, uint2& wn0, uint32_t& wh0, uint2& wn1, uint32_t& wh1, uint16_t& sc0, uint16_t& sc1) {
    const uint8_t* qp = Q_wide + (size_t)nb * kNblkQBytes + (size_t)iter_i * kIterQBytes + warp_q_off;
    wn0 = cert6_ldg64(qp + 8 * lane);
    wh0 = cert6_ldg32(qp + 256 + 4 * lane);
    wn1 = cert6_ldg64(qp + kCertTileBytes + 8 * lane);
    wh1 = cert6_ldg32(qp + kCertTileBytes + 256 + 4 * lane);
    const uint16_t* sp = sc_w + ((size_t)nb * kCertGroups + iter_i) * 128 + warp_sc_off;
    sc0 = __ldg(sp);
    sc1 = __ldg(sp + 8);
  };

  uint2 wn0, wn1;
  uint32_t wh0, wh1;
  uint16_t sc0_h, sc1_h;
  if (blockIdx.x < num_nblk) {
    load_q(blockIdx.x, 0, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
  }

  for (int nblk = blockIdx.x; nblk < num_nblk; nblk += gridDim.x) {
    const int n_cta = nblk * kBM;

    for (int iter = 0; iter < kCertGroups; ++iter) {
      const int st = iter & 1;
      uint8_t* sA = smem + st * kStageBytes;
      uint8_t* sB = sA + kSA;

      if (iter >= kStages) {
        mbar_wait(&mbar_mma[st], mma_phase[st]);
        mma_phase[st] ^= 1u;
      }

      const int s_idx = iter * kSlabs + slab;
      uint8_t* sB_slab = sB + slab * kSlabBytesB;
      const __nv_bfloat16* x_base = x_comp + (size_t)s_idx * kSlabK;
      constexpr int kChunksB = BN * 8;
#pragma unroll
      for (int c = tid_loc; c < kChunksB; c += 256) {
        const int r = c >> 3;
        const int ch = c & 7;
        const bool live = r < n_live;
        cp_async16_zfill(sB_slab + r * 128 + ((ch ^ (r & 7)) * 16),
                         x_base + (size_t)(live ? r : 0) * kK + ch * 8, live);
      }
      cp_async_commit();

      const float s0_f = __half2float(__ushort_as_half(sc0_h));
      const float s1_f = __half2float(__ushort_as_half(sc1_h));
      const __nv_bfloat162 sc2_0 = __float2bfloat162_rn(s0_f);
      const __nv_bfloat162 sc2_1 = __float2bfloat162_rn(s1_f);
      const __nv_bfloat162 off2_0 = __float2bfloat162_rn(-160.0f * s0_f);
      const __nv_bfloat162 off2_1 = __float2bfloat162_rn(-160.0f * s1_f);

      uint8_t* sA_slab = sA + slab * kSlabBytesA;
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_0) = cert6_dec_lo_scaled(wn0.x, wh0, sc2_0, off2_0);
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_1) = cert6_dec_hi_scaled(wn0.y, wh0, sc2_0, off2_0);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_0) = cert6_dec_lo_scaled(wn1.x, wh1, sc2_1, off2_1);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_1) = cert6_dec_hi_scaled(wn1.y, wh1, sc2_1, off2_1);

      if (iter + 1 < kCertGroups) {
        load_q(nblk, iter + 1, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
      }

      cp_async_wait0();
      __syncthreads();

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (tid == 0) {
        const uint32_t base_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
        const uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
#pragma unroll
        for (int sl = 0; sl < kSlabs; ++sl) {
          const uint32_t ba = base_a0 + sl * kSlabBytesA;
          const uint32_t bb = base_b0 + sl * kSlabBytesB;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t enable_d = (iter == 0 && sl == 0 && ks == 0) ? 0u : 1u;
            tcgen05_mma_bf16(taddr, make_smem_desc_128b(ba + ks * 32),
                             make_smem_desc_128b(bb + ks * 32), kIdesc, enable_d);
          }
        }
        tcgen05_commit(&mbar_mma[st]);
      }
    }

    // Overlap next nblk's iter=0 DRAM prefetch + radius load with the final MMA drain & epilogue!
    const int next_nblk = nblk + gridDim.x;
    if (next_nblk < num_nblk) {
      load_q(next_nblk, 0, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
    }
    if (tid < 128) {
      const int n = n_cta + tid;
      s_rad[tid] = (n < V) ? __ldg(radius_bf16 + n) : 0.0f;
    }

    for (int d = 0; d < kStages; ++d) {
      const int ds = (kCertGroups - 1 - d) & 1;
      mbar_wait(&mbar_mma[ds], mma_phase[ds]);
      mma_phase[ds] ^= 1u;
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    __syncthreads();

    float* smem_epi = reinterpret_cast<float*>(smem);
    constexpr int kEpiStride = kBM + 4;
    const bool full_8tiles = (nblk * 8 + 7 < ncta);

#pragma unroll
    for (int m0 = 0; m0 < BN; m0 += 16) {
      if (m0 >= n_live) break;
      if (warp < 4) {
        float acc16[16];
        tmem_ld_32x32b_x16(acc16, taddr_w + (uint32_t)m0);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int mi = 0; mi < 16; ++mi) smem_epi[mi * kEpiStride + tid] = acc16[mi];
      }
      __syncthreads();

      const int m_lim = min(16, n_live - m0);
      if (warp < m_lim) {
        const int mi = warp;
        const int m = m0 + mi;
        const float xn = __ldg(xn_in + m);
        const int half_w = lane >> 4;
        const int r16 = lane & 15;
        float row_lo = -INFINITY;
        float row_hi = -INFINITY;
#pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
          const int t8 = (tk << 1) + half_w;
          const int cta_out = nblk * 8 + t8;
          const int row_v = (t8 << 4) + r16;
          const int n = n_cta + row_v;
          const float s = smem_epi[mi * kEpiStride + row_v];
          const float b = s_rad[row_v] * xn;
          const float slop = (fabsf(s) + b) * (1.0f / 1048576.0f) + 1e-30f;
          float lo = s - b - slop;
          float hi = s + b + slop;
          if (n < V && !(isfinite(s) && isfinite(b) && xn <= 1048576.f)) any_bad = true;
          const bool real = (n < v_real);
          lo = real ? lo : -INFINITY;
          hi = real ? hi : -INFINITY;
#pragma unroll
          for (int o = 8; o >= 1; o >>= 1) {
            lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
          }
          if (cta_out < ncta) {
            if (r16 == 0) s_up[mi][t8] = hi;
            row_lo = fmaxf(row_lo, lo);
            row_hi = fmaxf(row_hi, hi);
          }
        }
        row_lo = fmaxf(row_lo, __shfl_xor_sync(0xffffffffu, row_lo, 16));
        row_hi = fmaxf(row_hi, __shfl_xor_sync(0xffffffffu, row_hi, 16));
        if (lane == 0) {
          s_tm[m] = fmaxf(s_tm[m], row_lo);
          s_hm[m] = fmaxf(s_hm[m], row_hi);
        }
      }
      __syncthreads();
      if (full_8tiles) {
        if (tid < m_lim * 2) {
          const int mi = tid >> 1;
          const int h4 = tid & 1;
          *reinterpret_cast<float4*>(upper + (size_t)(m0 + mi) * ncta + nblk * 8 + h4 * 4) =
              *reinterpret_cast<const float4*>(&s_up[mi][h4 * 4]);
        }
      } else if (tid < m_lim * 8) {
        const int mi = tid >> 3;
        const int t8 = tid & 7;
        if (nblk * 8 + t8 < ncta) upper[(size_t)(m0 + mi) * ncta + nblk * 8 + t8] = s_up[mi][t8];
      }
      __syncthreads();
    }
  }

  if (any_bad) atomicOr(flags + 1, 1);
  __syncthreads();
  if (tid < n_live) {
    partial_tm[blockIdx.x * BN + tid] = s_tm[tid];
    partial_hm[blockIdx.x * BN + tid] = s_hm[tid];
  }
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols) : "memory");
  }
}

__global__ void __launch_bounds__(32) k_cert_rowmax_reduce(
    const float* __restrict__ partial_tm,
    const float* __restrict__ partial_hm,
    const int* __restrict__ d_n_live,
    float* __restrict__ tm,
    float* __restrict__ hm,
    int gx,
    int stride_m) {
  const int m = blockIdx.x;
  if (m >= *d_n_live) return;
  const int lane = threadIdx.x;
  float lo = -INFINITY, hi = -INFINITY;
  for (int b = lane; b < gx; b += 32) {
    lo = fmaxf(lo, partial_tm[b * stride_m + m]);
    hi = fmaxf(hi, partial_hm[b * stride_m + m]);
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, s));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, s));
  }
  if (lane == 0) {
    tm[m] = lo;
    hm[m] = hi;
  }
}

template <int BN>
void launch_cert_wide_6bit(
    const __nv_bfloat16* x_comp, const int* d_n_live, const uint8_t* Q, const uint16_t* sc_c,
    const float* radius_bf16, const float* xn_in, int V, int v_real,
    float* upper, float* partial_tm, float* partial_hm, float* tm, float* hm,
    int ncta, int* flags, int M_cap, int max_ctas, cudaStream_t st) {
  constexpr size_t kSmem = kStages * kSlabs * (kSlabBytesA + BN * kSlabK * 2) + 128 + 2 * BN * sizeof(float);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(k_cert_wide_6bit_tcgen05<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cudaFuncSetAttribute(k_cert_wide_6bit_tcgen05<BN>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  const int num_nblk = (V + kBM - 1) / kBM;
  const int gx = (max_ctas > 0) ? min(num_nblk, max_ctas) : num_nblk;
  k_cert_wide_6bit_tcgen05<BN><<<dim3(gx, 1, 1), kThreads, kSmem, st>>>(
      x_comp, d_n_live, Q, sc_c, radius_bf16, xn_in, V, v_real, upper, partial_tm, partial_hm, ncta, flags);
  k_cert_rowmax_reduce<<<dim3(M_cap, 1, 1), 32, 0, st>>>(partial_tm, partial_hm, d_n_live, tm, hm, gx, BN);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cert_wide_screen_tcgen05(
    const torch::Tensor& x_comp, const torch::Tensor& d_n_live,
    const torch::Tensor& q, const torch::Tensor& sc_c, const torch::Tensor& radius,
    const torch::Tensor& xn, const torch::Tensor& upper,
    const torch::Tensor& partial_tm, const torch::Tensor& partial_hm,
    const torch::Tensor& tm, const torch::Tensor& hm,
    const torch::Tensor& flags, int64_t M_cap, int64_t V, int64_t v_real, int64_t max_ctas) {
  TORCH_CHECK(M_cap >= 1 && M_cap <= 64, "cert_wide_screen_tcgen05: M_cap=", M_cap);
  const c10::cuda::CUDAGuard guard(x_comp.device());
  const auto st = at::cuda::getCurrentCUDAStream();
  const int ncta = (int)(V / 16);
  auto* xc = reinterpret_cast<const __nv_bfloat16*>(x_comp.data_ptr());
  auto* nl = d_n_live.data_ptr<int>();
  auto* qp = q.data_ptr<uint8_t>();
  auto* sp = reinterpret_cast<const uint16_t*>(sc_c.data_ptr());
  auto* rp = radius.data_ptr<float>();
  auto* xp = xn.data_ptr<float>();
  auto* up = upper.data_ptr<float>();
  auto* ptm = partial_tm.data_ptr<float>();
  auto* phm = partial_hm.data_ptr<float>();
  auto* tmp = tm.data_ptr<float>();
  auto* hmp = hm.data_ptr<float>();
  auto* fp = flags.data_ptr<int>();
  if (M_cap <= 16) {
    launch_cert_wide_6bit<16>(xc, nl, qp, sp, rp, xp, (int)V, (int)v_real, up, ptm, phm, tmp, hmp, ncta, fp, (int)M_cap, (int)max_ctas, st);
  } else if (M_cap <= 32) {
    launch_cert_wide_6bit<32>(xc, nl, qp, sp, rp, xp, (int)V, (int)v_real, up, ptm, phm, tmp, hmp, ncta, fp, (int)M_cap, (int)max_ctas, st);
  } else {
    launch_cert_wide_6bit<64>(xc, nl, qp, sp, rp, xp, (int)V, (int)v_real, up, ptm, phm, tmp, hmp, ncta, fp, (int)M_cap, (int)max_ctas, st);
  }
}

// =========================================================================
// Thor sm_110a tcgen05 6-bit (INT6-g192) hot64k DFlash2 drafter logits GEMM
// Reuses Q_wide [num_nblk, 12, 3, 16, 384] + sc_w [num_nblk, 12, 128] (114.8 MB
// vs 156 MB FP8-row hot8 -> -0.15ms/step on BOTH C=1 & C=8, HIGHER top-1 acc!)
// =========================================================================
template <int BN>
__global__ void __launch_bounds__(kThreads, 1) k_hot64k_6bit_tcgen05(
    const __nv_bfloat16* __restrict__ x_in,
    int ldx,
    int M,
    const uint8_t* __restrict__ Q_wide,
    const uint16_t* __restrict__ sc_w,
    int N,
    __nv_bfloat16* __restrict__ out_bf16,
    int ldo) {
  constexpr int kSlabBytesB = BN * kSlabK * 2;
  constexpr int kSA = kSlabs * kSlabBytesA;
  constexpr int kSB = kSlabs * kSlabBytesB;
  constexpr int kStageBytes = kSA + kSB;
  constexpr uint32_t kTmemCols = (BN < 32) ? 32u : (uint32_t)BN;
  constexpr uint32_t kIdesc = make_idesc_bf16(kBM, BN);
  constexpr int kCertGroups = 12;
  constexpr int kCertTileBytes = 384;
  constexpr size_t kSlabQBytes = 16 * kCertTileBytes;        // 6,144 B
  constexpr size_t kIterQBytes = kSlabs * kSlabQBytes;       // 18,432 B
  constexpr size_t kNblkQBytes = kCertGroups * kIterQBytes;  // 221,184 B

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* mbar_mma = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint32_t* s_taddr_ptr = reinterpret_cast<uint32_t*>(mbar_mma + kStages);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slab = warp >> 3;   // 0..2
  const int wloc = warp & 7;    // 0..7
  const int tid_loc = tid & 255;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s_taddr_ptr))), "r"(kTmemCols)
                 : "memory");
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kStages; ++s) mbar_init(&mbar_mma[s], 1);
    }
  }
  __syncthreads();
  const uint32_t taddr = *s_taddr_ptr;
  const uint32_t taddr_w = taddr + ((uint32_t)(warp * 32) << 16);

  const int num_nblk = N / kBM;

  const int r0 = wloc * 16 + g;
  const int r1 = r0 + 8;
  const int sw0_0 = ((2 * t) ^ (r0 & 7)) * 16;
  const int sw0_1 = ((2 * t + 1) ^ (r0 & 7)) * 16;
  const int sw1_0 = ((2 * t) ^ (r1 & 7)) * 16;
  const int sw1_1 = ((2 * t + 1) ^ (r1 & 7)) * 16;

  uint32_t mma_phase[kStages] = {0, 0};

  const size_t warp_q_off = (size_t)slab * kSlabQBytes + (size_t)(wloc * 2) * kCertTileBytes;
  const int warp_sc_off = wloc * 16 + g;

  auto load_q = [&](int nb, int iter_i, uint2& wn0, uint32_t& wh0, uint2& wn1, uint32_t& wh1, uint16_t& sc0, uint16_t& sc1) {
    const uint8_t* qp = Q_wide + (size_t)nb * kNblkQBytes + (size_t)iter_i * kIterQBytes + warp_q_off;
    wn0 = cert6_ldg64(qp + 8 * lane);
    wh0 = cert6_ldg32(qp + 256 + 4 * lane);
    wn1 = cert6_ldg64(qp + kCertTileBytes + 8 * lane);
    wh1 = cert6_ldg32(qp + kCertTileBytes + 256 + 4 * lane);
    const uint16_t* sp = sc_w + ((size_t)nb * kCertGroups + iter_i) * 128 + warp_sc_off;
    sc0 = __ldg(sp);
    sc1 = __ldg(sp + 8);
  };

  uint2 wn0, wn1;
  uint32_t wh0, wh1;
  uint16_t sc0_h, sc1_h;
  if (blockIdx.x < num_nblk) {
    load_q(blockIdx.x, 0, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
  }

  for (int nblk = blockIdx.x; nblk < num_nblk; nblk += gridDim.x) {
    const int n_cta = nblk * kBM;

    for (int iter = 0; iter < kCertGroups; ++iter) {
      const int st = iter & 1;
      uint8_t* sA = smem + st * kStageBytes;
      uint8_t* sB = sA + kSA;

      if (iter >= kStages) {
        mbar_wait(&mbar_mma[st], mma_phase[st]);
        mma_phase[st] ^= 1u;
      }

      const int s_idx = iter * kSlabs + slab;
      uint8_t* sB_slab = sB + slab * kSlabBytesB;
      const __nv_bfloat16* x_base = x_in + (size_t)s_idx * kSlabK;
      constexpr int kChunksB = BN * 8;
#pragma unroll
      for (int c = tid_loc; c < kChunksB; c += 256) {
        const int r = c >> 3;
        const int ch = c & 7;
        const bool live = r < M;
        cp_async16_zfill(sB_slab + r * 128 + ((ch ^ (r & 7)) * 16),
                         x_base + (size_t)(live ? r : 0) * ldx + ch * 8, live);
      }
      cp_async_commit();

      const float s0_f = __half2float(__ushort_as_half(sc0_h));
      const float s1_f = __half2float(__ushort_as_half(sc1_h));
      const __nv_bfloat162 sc2_0 = __float2bfloat162_rn(s0_f);
      const __nv_bfloat162 sc2_1 = __float2bfloat162_rn(s1_f);
      const __nv_bfloat162 off2_0 = __float2bfloat162_rn(-160.0f * s0_f);
      const __nv_bfloat162 off2_1 = __float2bfloat162_rn(-160.0f * s1_f);

      uint8_t* sA_slab = sA + slab * kSlabBytesA;
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_0) = cert6_dec_lo_scaled(wn0.x, wh0, sc2_0, off2_0);
      *reinterpret_cast<uint4*>(sA_slab + r0 * 128 + sw0_1) = cert6_dec_hi_scaled(wn0.y, wh0, sc2_0, off2_0);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_0) = cert6_dec_lo_scaled(wn1.x, wh1, sc2_1, off2_1);
      *reinterpret_cast<uint4*>(sA_slab + r1 * 128 + sw1_1) = cert6_dec_hi_scaled(wn1.y, wh1, sc2_1, off2_1);

      if (iter + 1 < kCertGroups) {
        load_q(nblk, iter + 1, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
      }

      cp_async_wait0();
      __syncthreads();

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (tid == 0) {
        const uint32_t base_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
        const uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
#pragma unroll
        for (int sl = 0; sl < kSlabs; ++sl) {
          const uint32_t ba = base_a0 + sl * kSlabBytesA;
          const uint32_t bb = base_b0 + sl * kSlabBytesB;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t enable_d = (iter == 0 && sl == 0 && ks == 0) ? 0u : 1u;
            tcgen05_mma_bf16(taddr, make_smem_desc_128b(ba + ks * 32),
                             make_smem_desc_128b(bb + ks * 32), kIdesc, enable_d);
          }
        }
        tcgen05_commit(&mbar_mma[st]);
      }
    }

    const int next_nblk = nblk + gridDim.x;
    if (next_nblk < num_nblk) {
      load_q(next_nblk, 0, wn0, wh0, wn1, wh1, sc0_h, sc1_h);
    }

    for (int d = 0; d < kStages; ++d) {
      const int ds = (kCertGroups - 1 - d) & 1;
      mbar_wait(&mbar_mma[ds], mma_phase[ds]);
      mma_phase[ds] ^= 1u;
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    __syncthreads();

    float* smem_epi = reinterpret_cast<float*>(smem);
    constexpr int kEpiStride = kBM + 4;

#pragma unroll
    for (int m0 = 0; m0 < BN; m0 += 16) {
      if (m0 >= M) break;
      if (warp < 4) {
        float acc16[16];
        tmem_ld_32x32b_x16(acc16, taddr_w + (uint32_t)m0);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int mi = 0; mi < 16; ++mi) smem_epi[mi * kEpiStride + tid] = acc16[mi];
      }
      __syncthreads();

      const int m_lim = min(16, M - m0);
      if (tid < m_lim * 16) {
        const int mi = tid >> 4;
        const int c8 = tid & 15;
        const int base = mi * kEpiStride + c8 * 8;
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(smem_epi[base + 0], smem_epi[base + 1]));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(smem_epi[base + 2], smem_epi[base + 3]));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(smem_epi[base + 4], smem_epi[base + 5]));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(smem_epi[base + 6], smem_epi[base + 7]));
        uint4 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        pack.z = *reinterpret_cast<const uint32_t*>(&b2);
        pack.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)(m0 + mi) * ldo + n_cta + c8 * 8) = pack;
      }
      __syncthreads();
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(kTmemCols) : "memory");
  }
}

template <int BN>
void launch_hot64k_6bit(
    const __nv_bfloat16* x_in, int ldx, int M,
    const uint8_t* Q_wide, const uint16_t* sc_w, int N,
    __nv_bfloat16* out_bf16, int ldo, int max_ctas, cudaStream_t st) {
  constexpr size_t kSmem = kStages * kSlabs * (kSlabBytesA + BN * kSlabK * 2) + 128;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(k_hot64k_6bit_tcgen05<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    cudaFuncSetAttribute(k_hot64k_6bit_tcgen05<BN>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  const int num_nblk = N / kBM;
  const int gx = (max_ctas > 0) ? min(num_nblk, max_ctas) : num_nblk;
  k_hot64k_6bit_tcgen05<BN><<<dim3(gx, 1, 1), kThreads, kSmem, st>>>(
      x_in, ldx, M, Q_wide, sc_w, N, out_bf16, ldo);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hot64k_6bit_tcgen05(
    const torch::Tensor& x_in, const torch::Tensor& q_wide, const torch::Tensor& sc_w,
    const torch::Tensor& out_bf16, int64_t max_ctas) {
  const int64_t M = x_in.size(0);
  const int64_t K = x_in.size(1);
  const int64_t N = out_bf16.size(1);
  TORCH_CHECK(M >= 1 && M <= 128, "hot64k_6bit_tcgen05: M=", M);
  TORCH_CHECK(K == 2304 && N % 128 == 0, "hot64k_6bit_tcgen05: K=", K, " N=", N);
  const c10::cuda::CUDAGuard guard(x_in.device());
  const auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr());
  auto* qp = q_wide.data_ptr<uint8_t>();
  auto* sp = reinterpret_cast<const uint16_t*>(sc_w.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());
  const int ldx = (int)x_in.stride(0);
  const int ldo = (int)out_bf16.stride(0);
  if (M <= 16)       launch_hot64k_6bit<16>(xp, ldx, (int)M, qp, sp, (int)N, op, ldo, (int)max_ctas, st);
  else if (M <= 32)  launch_hot64k_6bit<32>(xp, ldx, (int)M, qp, sp, (int)N, op, ldo, (int)max_ctas, st);
  else if (M <= 64)  launch_hot64k_6bit<64>(xp, ldx, (int)M, qp, sp, (int)N, op, ldo, (int)max_ctas, st);
  else               launch_hot64k_6bit<128>(xp, ldx, (int)M, qp, sp, (int)N, op, ldo, (int)max_ctas, st);
}

void gemm_bf16x_cond(
    const torch::Tensor& x, const torch::Tensor& packed_w, int64_t N, int64_t K,
    const torch::Tensor& out, const torch::Tensor& state, int64_t max_ctas, int64_t max_sparse = 0) {
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= 128, "thor_bf16x_cond: M=", M);
  TORCH_CHECK(N % 8 == 0 && K % 64 == 0 && K <= 4096, "thor_bf16x_cond: N=", N, " K=", K);
  const c10::cuda::CUDAGuard guard(x.device());
  Params p{};
  p.x0 = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.x1 = p.x0;
  p.x2 = p.x0;
  p.ldx = x.stride(0);
  p.M = (int)M;
  p.rb1 = p.rb2 = p.rb3 = INT32_MAX;
  p.roff1 = p.roff2 = 0;
  p.W = packed_w.data_ptr<uint8_t>();
  p.N = (int)N; p.K = (int)K;
  p.out = out.data_ptr();
  p.ldo = out.stride(0);
  p.f32 = (out.scalar_type() == at::kFloat) ? 1 : 0;
  p.cert_state = state.data_ptr<int>();
  p.cert_max_sparse = (int)max_sparse;
  const auto st = at::cuda::getCurrentCUDAStream();

  if (M <= 16)      { if (p.f32) launch_one<16, true>(p, (int)max_ctas, st); else launch_one<16, false>(p, (int)max_ctas, st); }
  else if (M <= 32) { if (p.f32) launch_one<32, true>(p, (int)max_ctas, st); else launch_one<32, false>(p, (int)max_ctas, st); }
  else if (M <= 64) { if (p.f32) launch_one<64, true>(p, (int)max_ctas, st); else launch_one<64, false>(p, (int)max_ctas, st); }
  else              { if (p.f32) launch_one<128, true>(p, (int)max_ctas, st); else launch_one<128, false>(p, (int)max_ctas, st); }
}

}  // namespace thor_bf16x

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_bf16x", &thor_bf16x::gemm_bf16x,
        py::arg("x0"), py::arg("x1"), py::arg("x2"), py::arg("M"),
        py::arg("packed_w"), py::arg("N"), py::arg("K"),
        py::arg("rb1"), py::arg("rb2"), py::arg("rb3"), py::arg("roff1"), py::arg("roff2"),
        py::arg("out"), py::arg("max_ctas"), py::arg("use_streamk") = true,
        "Thor sm_110a tcgen05 12-bit bf16x GEMM v9 (768t 3-slab + Stream-K)");
  m.def("init_streamk_workspace", &thor_bf16x::init_streamk_workspace,
        "Pre-allocate Stream-K workspace outside CUDA graph capture");
  m.def("gemm_bf16x_argmax", &thor_bf16x::gemm_bf16x_argmax,
        "Thor sm_110a tcgen05 12-bit bf16x GEMM v9 with fused exact softcap+argmax (zero logits DRAM traffic)");
  m.def("cert_wide_screen_tcgen05", &thor_bf16x::cert_wide_screen_tcgen05,
        "Thor sm_110a tcgen05 6-bit certified wide LM head screen (M<=64, ~1.48ms, 100% exact)");
  m.def("hot64k_6bit_tcgen05", &thor_bf16x::hot64k_6bit_tcgen05,
        "Thor sm_110a tcgen05 6-bit INT6-g192 hot64k drafter logits GEMM (M<=128, ~0.48ms, zero extra VRAM)");
  m.def("gemm_bf16x_cond", &thor_bf16x::gemm_bf16x_cond,
        py::arg("x"), py::arg("packed_w"), py::arg("N"), py::arg("K"),
        py::arg("out"), py::arg("state"), py::arg("max_ctas"), py::arg("max_sparse") = 0,
        "Guarded Thor tcgen05 12-bit bf16x fallback GEMM v9");
}
