# AGX Thor (`sm_110a`, T5000) — 10-Round Nsight Optimization Report

## 1. Target Hardware & Model Specification

- **Host**: `192.168.1.113` (`lzc-pod-QQWKng`), NVIDIA Jetson AGX Thor 128 GB UMA (`122.86 GiB` visible)
- **GPU Architecture**: Blackwell `sm_110a` (20 SMs, 32 MB L2, 227 KB SMEM/SM, 273.024 GB/s LPDDR5X, 687.2 TOPS FP4 / 343.6 TOPS FP8 / 171.8 TOPS BF16, 5th-gen `tcgen05` UMMA, TMEM, TMA, PDL)
- **Driver / Toolkit / Profilers**: Driver `595.78`, CUDA `13.2` (container `torch 2.13.0+cu130`, `triton 3.7.1`, `flashinfer 0.6.18`), `nsys 2026.3.1`, `ncu 2026.1.1`
- **Model**: `OpenUncensored/Inkling-2-Mini-Uncensored` (pinned commit `4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`, 24 stored layers / 48 looped layer visits, NVFP4 + MXFP8 MoE + DSpark draft `mtp.safetensors`, merged 20 BF16 `wo_ud` uncensored deltas, `sha256=bae7d7b4506dbaf187c4e99d22cfa9a05ba6228990296d129e9360e4c8cfcc39`)
- **Benchmark Harness**: [`scripts/benchmark_inkling2.py`](file:///home/andy/lzc-aipod-lnkling-2-mini/scripts/benchmark_inkling2.py) — unprofiled HTTP SSE measurement across C=1 decode (prose + code), 4K cold-salt prefill, C=4 & C=8 concurrent aggregate decode, plus 7/7 mandatory accuracy & capability checks (`math_17x23=391`, `reasoning_puzzle_208`, OpenAI `tool_call`, `json_schema`, `vision_multimodal`, `needle_16k`, Prometheus `/metrics` delta).

---

## 2. Executive Summary (R0 Baseline vs Final Winner)

| Metric | R0 Baseline (`r0_baseline_warm.json`) | Final Winner (R9/R10) | Delta vs R0 |
|---|---:|---:|---:|
| **C=1 Decode (median prose)** | 36.45 tok/s | **51.69 tok/s** | **+41.8%** |
| **C=1 Decode (peak code)** | 47.12 tok/s | **63.14 tok/s** (R7: 68.70) | **+34.0% (+45.8% peak)** |
| **C=1 E2E (median)** | 35.70 tok/s | **50.00 tok/s** | **+40.1%** |
| **C=1 TTFT (median)** | 174.68 ms | **159.61 ms** (min 145.7 ms) | **-8.6%** |
| **C=4 Aggregate Decode** | 95.12 tok/s | **125.19 tok/s** | **+31.6%** |
| **C=8 Aggregate Decode** | 155.11 tok/s | **192.81 tok/s** (R7: 211.93) | **+24.3% (+36.6% peak)** |
| **GPU KV Cache Capacity** | 632,685 tokens (2.41× @ 262K) | **1,370,591 tokens (5.23× @ 262K)** | **+116.6% (2.17×)** |
| **GPU Decode Kernel Wall Time / Step (`nsys`)** | **55.8 ms/step** | **39.7 ms/step** | **-28.9%** |
| **7/7 Accuracy & Capability Gate** | **7/7 PASS** | **7/7 PASS** | **100% Exact** |

---

## 3. Round-by-Round Nsight Log (R0 – R10)

| Round | Nsight Evidence / Hypothesis | Optimization Applied | C=1 Med / Peak (tok/s) | 4K Prefill (tok/s) | C=4 Agg (tok/s) | C=8 Agg (tok/s) | 7/7 Gate | Decision |
|---|---|---|---:|---:|---:|---:|---|---|
| **R0** | Baseline `nsys` + `ncu` roofline: Humming MoE 47.9%, dense BF16 26.5%, DSpark draft 15.1%, `_sconv`+`_attn_res` 3.3%, `_combine_kernel` 13.6% PDL overlap; `cublas_lm_head` only 74.7% DRAM peak (6.4% SM, 13.5% warps). | Stock vLLM `v0.34.1rc0` + DSpark 7 (`probabilistic`), BF16 KV | 36.45 / 47.12 | 3,775.7 | 95.12 | 155.11 | PASS | Baseline |
| **R1** | `_sconv_kernel` + `_attn_res_row_kernel` run 96×/step separately (75.8 ms) because `use_native_conv_mix()` excludes `sm_110a`. | Compiled upstream `csrc/inkling2/conv_mix.cu` for `-gencode=arch=compute_110a,code=sm_110a` (227 KB SMEM, TMA bulk async, packed FP32 `__ffma2_rn`, PDL); gated to `tokens >= 20` so C=1 keeps full 20-SM utilization. | 35.60 / 45.58 | 3,643.2 | **101.11** | **163.17** | PASS | **KEEP** (gated `>=20`) |
| **R2** | `ncu` showed dense BF16 (`qkvr`, `wo_ud`, `lm_head` = 3.7 GB/step) is 100% bandwidth-bound. | Compiled & integrated `pico12` lossless 12-bit BF16 GEMV (`sm_110a` + PDL, `bf16x_check == 0` bit-exact) for all 48 target `qkvr`/`wo_ud` & FP32 `lm_head` (1.37×–1.49× faster than cuBLAS). | **39.09** / 42.21 | 3,538.7 | 96.80 | **166.49** | PASS | **KEEP** |
| **R3** | `nsys` showed DSpark draft (`lm_head` 3.68 ms + 7× Markov fold 2.91 ms + 3 layers 1.82 ms = 8.41 ms/step) reads 2.17 GB/step. | Implemented native `ops/draftbytes.py` per-row INT8 compression (`fold8,head8,layers8`), cutting ~1,080 MB/step draft DRAM with 7-bit mantissa precision and zero target distribution change. `nsys` R3 confirmed draft dropped 8.41 → **4.44 ms/step (1.90×)**. | 39.05 / **52.58** | 3,737.3 | 98.79 | **171.77** | PASS | **KEEP** |
| **R4** | `nsys` R3 exposed `pico12` `lm_head` using `wk=16` (3.26 ms) and `_combine_kernel` launching 288 PDL CTAs 2.75 us into `humming w2` + 48 redundant `clamp_min` launches. | Shape-aware `pico12` `wk=8` for `N>=4096` (`lm_head` 3260→2783 us, -14.6%; distinct QKV 194→187 us), `draftbytes` `head8` `bn=32 bk=256 s=4` (1935→1838 us), `_combine_kernel` `INKLING2_COMBINE_NO_PDL=1`, removed Thor `clamp_min`. | **42.31 / 54.03** | 3,764.2 | **104.34** | **173.52** | PASS | **KEEP** |
| **R5** | At C=4/C=8 (`M=32,64`), `pico12` falls back to 16-bit cuBLAS. | Compiled `inkling_wide` (`sm_110a` 12-bit `mma.sync` wide GEMM reusing `pico12` buffer with 0 extra VRAM; 1.25×–1.55× faster than cuBLAS). Capped `qkvr`/`lm_head` to `M<=48` and `wo_ud` (`split=2`) to `M<=64`. | **44.07** / 53.27 | 3,696.4 | **104.77** | 162.84* | PASS | **KEEP** (capped) |
| **R6** | `nsys` R3 showed Humming MoE is 53% of remaining GPU time because `num_spec=7` verifies 8 rows (~42 distinct experts/layer) while positions 4–6 accept <12%. | Added verify-width cap in `dspark.py` (`num_spec=4`, 5 verify rows), cutting distinct MoE experts ~30% and 3 Markov fold calls with 100% exact target distribution. | **50.95 / 63.76** | 3,700.9 | **110.69** | **187.99** | PASS | **KEEP** |
| **R7** | Pareto sweep of verify width `num_spec=3` (4 verify rows) vs `4` (5 verify rows). | `num_spec=3`: pushed C=1 peak to 68.70 tok/s and C=8 aggregate to 211.93 tok/s (mean accept 2.225). | **51.18 / 68.70** | 2,939.0 | 103.37 | **211.93** | PASS | **KEEP** |
| **R8** | `attention.py:295` & `speculator_config.py:18` gated native FP8 KV cache behind `sm_120`, excluding Thor `sm_110a` despite native `cvt.rn.f16x2.e4m3x2` hardware support and 350% KV padding warnings. | Unlocked `--kv-cache-dtype fp8` (target FP8, draft BF16) + `--max-num-batched-tokens 4096`. KV capacity jumped 632K → **1,370,591 tokens (5.23× @ 262K)** with zero padding warnings. | **51.55** / 64.27 | 3,562.7 | **117.84** | **195.31** | PASS | **KEEP** |
| **R9** | `probabilistic` draft writes 201K-vocab `draft_logits` + Gumbel softmax every step; `ops/attention_sm90.py` hardcoded `num_stages=2` (for 99 KB SM12x) ignoring Thor's 227 KB SMEM; Vision encoder ran eager. | Enabled `draft_sample_method="greedy"`, `cudagraph_mm_encoder=true`, `attn_sm90 num_stages=3` on `sm_110a`, `--max-num-batched-tokens 8192`. | **51.69** / 63.14 | 3,487.5 | **125.19** | **192.81** | PASS | **KEEP** (Winner) |
| **R10** | Final consolidation A/B (`batched=4096` vs `8192`), 64K & 128K long-context stress test, and final `nsys` steady-state before-vs-after proof. | Confirmed `batched=8192` (R9) wins on throughput (`51.69` vs `49.62` C=1, `192.81` vs `187.28` C=8); 64K (2,317 tok/s) & 128K (1,679 tok/s) prompts completed stably without OOM. | 49.62 / 58.60 (R9: **51.69**) | 3,460.5 | 125.00 | 187.28 | PASS | **KEEP R9 stack** |

---

## 4. Kernel-Level Nsight Systems (`nsys`) Before vs After Proof

Measured with `/opt/nvidia/nsight-systems/2026.3.1/bin/nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --capture-range=cudaProfilerApi` on identical C=1 steady-state decode workloads (`docs/results/thor/r0_nsys_kern_sum.csv` vs `docs/results/thor/r10_nsys_kern_sum.csv`):

| Kernel Family | R0 Baseline (ms / step) | R10 Final (ms / step) | Speedup / Reduction |
|---|---:|---:|---:|
| **Humming NVFP4 MoE (`w13` + `w2`)** | 23.30 ms | **16.11 ms** | **-30.9%** |
| **Humming MXFP8 MoE (`w13` + `w2`)** | 3.46 ms | **2.53 ms** | **-26.9%** |
| **Target Dense BF16 (`qkvr`, `wo_ud`, `lm_head`)** | 14.30 ms (cuBLAS) | **12.28 ms** (`pico12`+`wide12`) | **-14.1%** |
| **DSpark Draft GEMMs (`lm_head`, Markov fold, 3 layers)** | 8.41 ms (cuBLAS) | **3.54 ms** (`_w8_row_mm_kernel`) | **-57.9% (2.38×)** |
| **Attention (`_rel_attention` + `_rel_decode_combine`)** | 1.02 ms | **0.71 ms** (`num_stages=3` + FP8 KV) | **-30.4%** |
| **`_combine_kernel` PDL Overlap Contention** | 8.82 ms overlapped (183.8 us avg) | **<0.2 ms (~3.5 us avg)** | **Eliminated** |
| **Total True GPU Wall Time / Decode Step** | **~55.8 ms/step** | **~39.7 ms/step** | **-28.9% (1.41×)** |

---

## 5. Production Winning Configuration for AGX Thor (`sm_110a`)

- **Environment**:
  - `INKLING2_THOR_CONV_MIX=1`
  - `INKLING2_PICO12=dense,lmhead`
  - `INKLING2_WIDE=1`
  - `INKLING2_DRAFTBYTES=fold8,head8,layers8`
  - `INKLING2_COMBINE_NO_PDL=1`
- **vLLM Launch Flags**:
  - `--quantization inkling2 --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.72 --kv-cache-dtype fp8`
  - `--compilation-config '{"cudagraph_mm_encoder":true}'`
  - `--reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling`
  - `--speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy"}'`
- **Raw Benchmark & Nsight Artifacts**: `docs/results/thor/r{0..10}_*.json`, `r{0,3,10}_nsys_kern_sum.csv`.
