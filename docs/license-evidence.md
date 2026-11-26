# License & Distribution Evidence (`cloud.lazycat.aipod.inkling-2-mini-uncensored`)

## 1. Upstream Model Snapshot

- **Model**: `OpenUncensored/Inkling-2-Mini-Uncensored`
- **Pinned Immutable Revision**: `4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`
- **Base Model**: `thinkingmachines/Inkling-2-Mini`
- **License**: `Apache-2.0` (both base model and abliterated fine-tune explicitly declare `license: apache-2.0` in Hugging Face metadata and `README.md`)
- **Gated / Auth Required**: `false` (`gated: false`, `private: false`)
- **Dual-Source Redistribution Permitted**: **YES** — Apache-2.0 permits redistribution and mirroring to both Hugging Face and ModelScope with attribution and license preservation.

## 2. Inference Runtime & Reference Overlays

- **Inference Engine**: SGLang (`lmsysorg/sglang:inkling-2-mini`, Apache-2.0) — satisfies §14.1 preference for SGLang/vLLM over PyTorch.
- **Reference Optimization Project**: `knapcio/Inkling-2-Mini-1x-DGX-Spark` (MIT License, incorporating `pico` `bf16x` MIT License, Copyright (c) 2026 Andy Shu).
- **Attribution**: All MIT and Apache-2.0 notices (`LICENSE`, `NOTICE`, `CREDITS.md`) are preserved in the repository and dual-source runtime release.

## 3. Remote Code & Security Audit (§16.2)

- `config.json` specifies `"architectures": ["Inkling2LoopForConditionalGeneration"]` and `"model_type": "inkling2_loop"`, natively implemented in SGLang (`sglang.srt.models.inkling2`), requiring **no** `trust_remote_code`.
- Model weights are stored in `safetensors` (`model-00001-of-00001.safetensors`, `mtp.safetensors`). Note: `edit.pt` (20.9 KB) is an informational abliteration metadata file not loaded during inference; it is excluded from runtime loading (`model.safetensors.index.json` references only `.safetensors`).
- Zero-egress offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) verified on target hardware with read-only `/model` mount.
