# Inkling-2-Mini-Uncensored — NVIDIA Jetson AGX Orin 64GB (`sm_87`) 10-Round Nsight Optimization & Hardware Accelerator Report

## 1. Executive Summary

This report documents the hardware accelerator study, baseline porting, and **10 full iterative rounds of `"Nsight 性能剖析 -> 性能优化 -> 性能复测"`** for **OpenUncensored/Inkling-2-Mini-Uncensored** (`vLLM v0.34.1rc0` + `Inkling2` + PR `#69165` + PR `#69230` + `DSpark` native speculative decoding) on **NVIDIA Jetson AGX Orin 64GB (`192.168.1.86`, JetPack 7 / L4T R39.2.1, `sm_87`, CUDA 13.2)**.

Every round was validated with unprofiled end-to-end serving benchmarks (`scripts/benchmark_inkling2.py`) and the **7/7 functional & accuracy suite** (`math_17x23=391`, `reasoning_puzzle_208`, `tool_call`, `json_schema`, `vision_multimodal`, `needle_16k`, and Prometheus `/metrics` `vllm:*` token ledger + `DSpark` acceptance tracking). All Orin-specific tuning is strictly isolated to `sm_87` per `model-host-protocol.md` §18.8.4 without disturbing AGX Thor (`sm_110a`).

### Headline End-to-End Gains (R0 Baseline → R9/R10 Winning Production Profile)

| Metric | R0 Baseline | Final Winner (R9) | Best Observed Across Rounds | Delta vs R0 |
|---|---:|---:|---:|---:|
| **C=1 Median Decode** | 23.55 tok/s | **34.63 tok/s** | 34.65 tok/s (R8) | **+47.0%** |
| **C=1 Peak Decode (Code)** | 26.09 tok/s | **34.72 tok/s** | **38.38 tok/s** (R5) | **+33.1% (+47.1% peak)** |
| **C=1 Median E2E Throughput** | 22.95 tok/s | **33.46 tok/s** | **33.46 tok/s** (R9) | **+45.8%** |
| **C=1 Median TTFT (Min)** | 307.7 ms | **287.7 ms (240.1 ms min)** | 282.6 ms (R5) | **-6.5%** |
| **4K Cold Prefill Throughput** | 1,305.7 tok/s | **1,370.6 tok/s** | **1,378.0 tok/s** (R4) | **+5.0%** |
| **C=4 Aggregate (Per-Stream)** | 63.08 (21.74) tok/s | **76.25 (24.70) tok/s** | **76.34 (24.71) tok/s** (R8) | **+20.9% (+13.6%)** |
| **C=8 Aggregate** | 92.29 tok/s | **110.17 tok/s** | **127.90 tok/s** (R4) | **+19.4% (+38.6% peak)** |
| **384×384 Vision E2E (`cudagraph_mm_encoder`)** | Eager ViT | **733.1 ms** (±3 ms jitter) | 673.9 ms min | 25 CUDA graphs |
| **78K Long-Context Needle Recall** | Untested | **PASS (`77,826` tokens, `856.0 tok/s`)** | Exact match `ORIN-AMPERE-64K-8821` | Zero OOM on 64GB UMA |
| **Effective Step Latency** | 105.4 ms/step | **67.6 ms/step** | 67.6 ms/step | **-35.9%** |
| **7/7 Functional & Accuracy Checks** | 7/7 PASS | **7/7 PASS** | 10/10 rounds 7/7 PASS | Zero degradation |

---

## 2. AGX Orin 64GB Hardware Accelerator Analysis

### 2.1 Compute, Memory & Accelerator Inventory (`192.168.1.86`, `lzc-aipod-ipslmk`)

| Subsystem | Specification | Role in Inkling-2-Mini Serving |
|---|---|---|
| **GPU (`sm_87` Ampere)** | 16 SMs @ 1300.5 MHz (`NV Power Mode: MAXN`), 2048 CUDA cores, 64× 3rd-gen Tensor Cores (`mma.sync` BF16/FP16/INT8), **164 KB SMEM/SM**, **4 MB L2**, **204.8 GB/s LPDDR5**, **61.4 GiB UMA** | Primary inference engine: NVFP4/MXFP8 MoE (`Humming`), 12-bit packed BF16 GEMV/GEMM (`pico12`/`wide12`), INT8 DSpark draft (`draftbytes`), Triton 3-stage attention, ViT CUDA Graphs |
| **2× NVDLA v2.0** | `/dev/nvhost-ctrl-nvdla0`, `/dev/nvhost-ctrl-nvdla1` | **Hardware-probed via `trtexec` (TensorRT v10.16.02 on L4T R39.2.1)**: `--useDLACore=0 --fp16 --allowGPUFallback` returns `Cannot create DLA engine, 0 not available`. JetPack 7's unified Tegra/SBSA TensorRT 10.16 stack does not expose legacy NVDLA v2.0 execution, and NVDLA v2.0 hardware natively lacks BF16, dynamic-shape 2D RoPE, and arbitrary LayerNorm/GELU ops required by `Inkling2VisionEncoder`. Offloading ViT to **SM87 Tensor Cores + 25 Vision CUDA Graphs** is strictly superior (`733.1 ms` full multimodal E2E). |
| **PVA v2.0** | `/dev/nvhost-ctrl-pva0` | Fixed-function VPU designed for computer-vision warp/optical-flow/VPI pipelines; not programmable for BF16 transformer inference. |
| **CPU Complex** | 12× Arm Cortex-A78AE | Async FastAPI/Uvicorn, `tiktoken` tokenizer, PNG preprocessing, vLLM scheduler & CUDA-graph dispatch. Capping `OMP_NUM_THREADS=4` prevents OpenMP thread oversubscription on ARM cores during concurrent decode. |
| **Profiling Stack** | Host `/opt/nvidia/nsight-systems/2026.3.1/bin/nsys`, `/opt/nvidia/nsight-compute/2026.1.1/ncu` (Driver 595.78, CUDA 13.2) | Mounted read-only into `--runtime=nvidia` containers without touching `/opt/nvidia` symlinks; `ncu` invoked with `--cache-control none` as required on `sm_87` UMA. |

### 2.2 Critical Architectural Contrast vs AGX Thor (`sm_110a`) — Protocol §18.8.4

| Capability | AGX Thor (`sm_110a` Blackwell) | AGX Orin (`sm_87` Ampere) | Architectural Consequence |
|---|---|---|---|
| **FP8 Conversion PTX (`cvt.rn.f16x2.e4m3x2`)** | **Hardware native** | **Absent** (software bitwise LUT `_e4m3_f16`) | Thor R8 FP8 KV is a pure win (`+116.6%` KV, faster decode); Orin R7 FP8 KV **crashes 4K prefill 3.0×** (`1,375 → 461 tok/s`) → **REJECTED on Orin, KEPT on Thor**. |
| **SM Count & L2 Cache** | 20 SMs, 32 MB L2, 227 KB SMEM/SM | 16 SMs, 4 MB L2, 164 KB SMEM/SM | `pico12` crossover is `M≤16` (`wk=8/16`) on Thor vs `M≤8` (`wk=4/8/16`) on Orin; `wide12` wins through `M≤64` on Thor vs `M≤20` on Orin. |
| **Hopper/Blackwell TMA & PDL (`griddepcontrol`)** | Native (`sm_90+` / `sm_110a`) | Absent (`sm_87`) | `conv_mix.cu` (TMA) and PDL are strictly gated to `sm_110a`; `pico12`/`wide12` guard `griddepcontrol.*` with `__CUDA_ARCH__ >= 900`. |
| **Humming NVFP4 MoE Occupancy** | High default occupancy on 20 SMs | Default `(8,256,64)` ran at **`num_ctas_per_sm=1` (16.67% occupancy!)** | Orin-only `INKLING2_ORIN_HUMMING_TUNE=1` unlocks `(8,128,128) ctas=2 s=4` & `(8,128,64) ctas=4 s=4` for narrow decode rows (`-8.6%` to `-12.0%` kernel time). |

---

## 3. Baseline Nsight Profiling (`R0`: `r0_nsys_kern_sum.csv` & `ncu`)

Steady-state C=1 decode profiling (`nsys` over 39 target verify steps, total GPU time `3,445 ms` ≈ **`88.3 ms/step`**) exposed four dominant bottlenecks on Orin `sm_87`:

1. **Humming NVFP4/MXFP8 MoE GEMMs (`48.1%` of GPU time, `1,658 ms`)**:
   - `humming_nvfp4_w13` (`(8,256,64)`): `954.4 ms` (`27.7%`, avg `570.8 us/layer`)
   - `humming_nvfp4_w2` (`(8,256,64)`): `509.7 ms` (`14.8%`, avg `304.8 us/layer`)
   - `humming_mxfp8` (layers 0–3): `194.8 ms` (`5.6%`)
   - `ncu --cache-control none` revealed `humming_nvfp4_w13` launched at **`num_ctas_per_sm=1` (16.67% active warp occupancy)** — starving Orin's 16 SMs and 204.8 GB/s memory bus.
2. **Dense BF16 Attention Projections & DSpark Draft (`34.8%` of GPU time, `1,201 ms`)**:
   - `ampere_bf16_s16816gemm_64x64` (`22.1%`, `761.6 ms`) + `128x64` (`7.6%`, `260.6 ms`) + `cutlass_80_wmma` (`5.1%`, `179.1 ms`) were completely bandwidth-bound reading 2 B/weight BF16 weights over 204.8 GB/s LPDDR5.
3. **BF16 `lm_head` (`201,024 × 2,304`, `5.9%` of GPU time, `203.9 ms`)**:
   - `ampere_s16816gemm_bf16_64x64`: **`5.227 ms / step`**!
   - `ncu --cache-control none` confirmed **`5.22 ms`** duration at only **`16.61%` warp occupancy**.
4. **DSpark Over-Drafting (`num_spec=7`, 8 tokens/step)**:
   - Pushing 8 tokens through 256-expert NVFP4 MoE on 16 SMs inflated routed expert count per step, multiplying MoE weight traffic by ~1.4× despite `mean_accept_len = 2.482`.

---

## 4. 10-Round Nsight Optimization Log (R0 → R10)

All raw benchmark JSONs are archived in [docs/results/orin/](file:///home/andy/lzc-aipod-lnkling-2-mini/docs/results/orin/).

| Round | Optimization Applied | C=1 Med / Peak (tok/s) | C=1 E2E (tok/s) | TTFT Med (ms) | 4K Prefill (tok/s) | C=4 Agg (Per-Stream) | C=8 Agg | Mean Accept | 7/7 | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **R0** | Baseline (`vLLM v0.34.1rc0`, `num_spec=7`, BF16 KV) | 23.55 / 26.09 | 22.95 | 307.7 | 1,305.7 | 63.08 (21.74) | 92.29 | 2.482 | PASS | Baseline |
| **R1** | `INKLING2_ORIN_HUMMING_TUNE=1` + 164 KB SMEM pipeline unlock (`linear.py:220`) | 23.75 / 29.69 | 23.19 | 337.7 | 1,369.2 | 55.01 (19.78) | 89.23 | 2.379 | PASS | **KEEP** (tightened narrow-N `<=144` rows so C=4/C=8 use wide `(8,256,64) ctas=2 s=4`) |
| **R2** | `pico12` lossless 12-bit BF16 GEMV compiled for `sm_87` (`PDL=0`, `MAX_M=8`, initial `wk=16`) | 22.78 / 28.90 | 22.13 | 369.3 | 1,371.1 | 53.79 (19.00) | 91.00 | 2.336 | PASS | **TUNED IN R3** (`wk=16` over-reduced on 16 SMs) |
| **R3** | Shape-aware `pico12` (`lm_head wk=4` **1.43×**, `qkvr wk=8` **1.38×**, `wo_ud wk=16` **1.66×**) + `draftbytes` INT8 (`fold8` **1.82×**, `head8` **2.10×**, `layers8` **1.69×**) | **28.35 / 32.48** | 24.41 | 351.4 | 1,349.2 | 58.08 (20.83) | 95.56 | 2.430 | PASS | **KEEP** (`+20.4%` C=1 decode) |
| **R4** | DSpark verify-width cap `num_spec=4` (cuts routed MoE experts per verify step) | **34.28 / 35.48** | 28.33 | 292.9 | **1,378.0** | **68.45** (22.19) | **127.90** | 2.343 | PASS | **KEEP** (`+45.6%` C=1, `+38.6%` C=8!) |
| **R5** | DSpark `num_spec=3` + `draft_sample_method="greedy"` | 32.78 / **38.38** | **31.75** | **282.6** | 1,356.3 | 64.63 (**24.96**) | 123.20 | 2.175 | PASS | **PARTIAL KEEP** (`greedy` wins latency/peak; test `num_spec=4 greedy` in R6) |
| **R6** | `inkling_wide` (`wide12` 12-bit `mma.sync` GEMM on `sm_87`: **1.21×–1.41×** @ `M=16..20`) + `num_spec=4 greedy` | **34.63** / 34.72 | 30.65 | 331.4 | 1,374.7 | 67.39 (**24.68**) | 106.47 | 2.321 | PASS | **KEEP WITH CAP** (`wide12` wins C=4 `+11.2%` per-stream; cap `M` to avoid C=8 `M=40` overhead) |
| **R7** | `--kv-cache-dtype fp8` (`util=0.72`, KV `217K → 500K` tokens; warm re-bench verified zero JIT) | 31.67 / 38.19 | 30.64 | 302.0 | **460.9 (-66.5%)** | 72.51 (23.03) | 103.50 | 2.324 | PASS | **REJECT FP8 KV on `sm_87`** (no hardware FP8 `cvt`; software E4M3 slows prefill 3.0×; keep `util=0.72` + BF16 KV & `max_batched=2048` to save 5.3 GiB UMA) |
| **R8** | `INKLING2_SM87_ATTN_3S=1` (`num_stages=3` on 164 KB SMEM) + `--compilation-config '{"cudagraph_mm_encoder":true}'` (25 ViT CUDA graphs) + BF16 KV | **34.65 / 34.73** | 30.67 | 331.9 | 1,374.9 | **76.34 (24.71)** | 110.19 | 2.328 | PASS | **KEEP** (New C=1 & C=4 records; 384×384 Vision `733.1 ms` warm median) |
| **R9** | `wide12` capped `M≤20` (`sm_87`) + `VLLM_USE_FLASHINFER_SAMPLER=0` + `OMP_NUM_THREADS=4` (12× A78AE) | **34.63 / 34.72** | **33.46** | **287.6** | 1,370.6 | **76.25 (24.70)** | 110.17 | **2.340** | PASS | **KEEP — FINAL ORIN WINNER** (`+47.0%` C=1, `+45.8%` E2E, `+20.9%` C=4, zero `nvcc` at runtime!) |
| **R10** | Final verification: `num_spec=4 probabilistic` A/B + **77,826-token (~78K) Needle Recall** + Final `nsys` & `ncu` | 34.64 / 34.72 | 33.44 | 293.3 | 1,375.6 | 72.52 (22.52) | 104.99 | 2.297 | PASS | **R9 `greedy` beats R10 `probabilistic` on C=4/C=8/accept; 78K needle 100% PASS** |

---

## 5. Final Nsight Proof (`R0` vs `R10` `nsys` & `ncu --cache-control none`)

### 5.1 `ncu --cache-control none` Kernel-Level Proof on `sm_87`

| Kernel (`sm_87` AGX Orin) | R0 Baseline | R10 Optimized | Improvement |
|---|---|---|---|
| **`lm_head` (`201,024 × 2,304`, `M=5`)** | `ampere_s16816gemm_bf16_64x64`: **`5.22 ms`**, warp occupancy **`16.61%`** | `pico12 k_gemv16` (`wk=4`, 12-bit packed): **`4.16 ms`** (`4.08 ms` in `nsys`), warp occupancy **`65.42%`**, SM throughput `45.63%` | **-20.3% duration (`1.43×` vs eager cuBLAS), 3.94× warp occupancy** |
| **Humming NVFP4 MoE `w13` (`M≤144`)** | `(8,256,64) ctas=1` (`16.67%` occupancy) | `(8,128,128) ctas=2 s=4` (Orin SM87 tuned) | **-8.6% kernel time, 2× CTA residency** |
| **Humming NVFP4 MoE `w2` (`M≤144`)** | `(8,256,64) ctas=1` | `(8,128,64) ctas=4 s=4` (Orin SM87 tuned) | **-12.0% kernel time, 4× CTA residency** |
| **DSpark Draft (`fold8`/`head8`/`layers8`)** | BF16 cuBLAS/CUTLASS (2 B/weight) | Symmetric per-row INT8 (`_w8_row_mm_kernel`, 1 B/weight, 7-bit mantissa) | **1.69×–2.10× faster, zero acceptance loss** |
| **Relative Paged Attention (`_rel_attention_kernel`)** | `num_stages=2`: `20.32 us` median | `num_stages=3` (164 KB SMEM): **`18.34 us`** median | **-9.7% kernel duration** |

### 5.2 Long-Context Stress Test on Orin 64GB UMA (`r10_64k_needle.json`)

- **Prompt length**: `77,826` tokens (~78K context)
- **Wall time**: `90.92 s` (`856.0 tok/s` effective prefill + 111-token reasoning/decode)
- **Needle recall**: Exact match `ORIN-AMPERE-64K-8821` (**PASS**, zero OOM on 61.4 GiB UMA)

---

## 6. Locked Production Configuration for AGX Orin 64GB JP7 (`sm_87`)

```bash
# Strictly Orin sm_87 isolated environment variables (§18.8.4)
INKLING2_ORIN_HUMMING_TUNE=1
INKLING2_PICO12=dense,lmhead
INKLING2_PICO12_MAX_M=8
INKLING2_WIDE=1
INKLING2_DRAFTBYTES=fold8,head8,layers8
INKLING2_SM87_ATTN_3S=1
VLLM_USE_FLASHINFER_SAMPLER=0
OMP_NUM_THREADS=4

# vLLM v0.34.1rc0 flags
--quantization inkling2
--max-model-len 131072
--max-num-seqs 8
--max-num-batched-tokens 2048
--gpu-memory-utilization 0.72
--compilation-config '{"cudagraph_mm_encoder":true}'
--reasoning-parser inkling
--enable-auto-tool-choice --tool-call-parser inkling
--speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"greedy"}'
```
