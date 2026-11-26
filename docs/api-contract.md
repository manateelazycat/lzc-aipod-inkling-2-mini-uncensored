# Runtime API Contract (`cloud.lazycat.aipod.inkling-2-mini-uncensored`)

## 1. Public Service Identity

- **LPK Package ID**: `cloud.lazycat.aipod.inkling-2-mini-uncensored`
- **Public Model Name**: `Inkling 2 Mini Uncensored`
- **Public Model ID**: `inkling-2-mini-uncensored`
- **Default API Port**: `18152` (host network, `AIPOD_METRICS_PORT=18152`)
- **API Style**: OpenAI-compatible HTTP/JSON + SSE streaming + Prometheus `/metrics`
- **Modalities**: Text + Image input (`image-text-to-text`, multimodal), Text + Reasoning + Tool Calls output
- **Tokenstats Units (§17)**: `inputUnit: "multimodal"`, `outputUnit: "text"`, `kind: "text"`, `unit: "requests"`

## 2. Health & Readiness Semantics (§14.1, §4.3)

- **Endpoint**: `GET http://<device-ip>:18152/v1/models`
- **Ready Criterion**: HTTP `200`, JSON `object: "list"`, and `data[].id` contains `"inkling-2-mini-uncensored"`.
  - SGLang registers the served model route only after full weight load, overlay preparation, KV pool initialization, and CUDA Graph capture complete.
- **Container Healthcheck**: Python HTTP check against `http://127.0.0.1:18152/v1/models` verifying `inkling-2-mini-uncensored` presence (`interval: 10s`, `timeout: 10s`, `retries: 18`, `start_period: 20m`).

## 3. Inference Endpoints

1. `GET /v1/models`: Lists `inkling-2-mini-uncensored`.
2. `POST /v1/chat/completions`:
   - Supports `stream: false` and `stream: true` (SSE `data: {...}\n\n`, first valid non-empty content/reasoning delta counts as TTFT).
   - Supports `chat_template_kwargs: {"reasoning_effort": "none"|"minimal"|"low"|"medium"|"high"|"xhigh"|float}`.
   - Separates reasoning into `message.reasoning_content` (parser: `inkling`).
   - Supports OpenAI function `tools` / `tool_choice` (parser: `inkling2`).
   - Supports structured outputs `response_format: {"type": "json_schema", ...}` (`xgrammar`).
   - Supports multimodal base64 image URLs (`content: [{"type": "image_url", ...}, {"type": "text", ...}]`).
3. `GET /metrics`:
   - Native SGLang Prometheus counters (`sglang:prompt_tokens_total`, `sglang:generation_tokens_total`, `sglang:num_requests_total`, etc.), exposed on `AIPOD_METRICS_PORT=18152` without triggering inference or GPU sync.

## 4. Concurrency, Context, and Limits

- **Context Length**: `16,384` – `262,144` tokens (step `1,024`, default `131,072`).
- **Concurrency**: Up to `8` concurrent sequences (`maxConcurrency: 8`).
- **Offline Execution**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, read-only `/model` mount, `pull_policy: never`.
