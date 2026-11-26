#!/usr/bin/env python3
"""Drive a live vLLM server wrapped in `nsys profile --capture-range=cudaProfilerApi`
through steady-state warmup, then capture exact C=1 decode, 4K prefill, and C=4 decode
kernels between /start_profile and /stop_profile.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request


def post_json(url: str, body: dict | None = None, timeout: float = 300.0) -> dict | str:
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except ValueError:
            return raw


def wait_ready(base: str, timeout: float = 360.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server at {base} not ready within {timeout}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18152")
    p.add_argument("--model", default="inkling-2-mini-uncensored")
    p.add_argument("--mode", choices=["decode", "prefill", "c4", "mixed"], default="decode")
    args = p.parse_args()
    base = args.url.rstrip("/")

    wait_ready(base)
    # Warmup all code paths before profiling starts
    post_json(
        base + "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Warmup: explain GPU L2 cache in two sentences."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
    )
    if args.mode in ("prefill", "mixed"):
        warm_pf = ("alpha beta gamma delta epsilon zeta eta theta " * 260)
        post_json(
            base + "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": warm_pf + "\nSummarize in one word."}],
                "max_tokens": 2,
                "temperature": 0.0,
                "chat_template_kwargs": {"reasoning_effort": "none"},
            },
        )

    post_json(base + "/start_profile")
    try:
        if args.mode == "decode":
            post_json(
                base + "/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "[prof-c1] Explain how GPU memory bandwidth limits MoE decoding."}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                },
            )
        elif args.mode == "prefill":
            doc = ("harbor lantern meadow copper violet signal orchard granite ember willow " * 400)
            post_json(
                base + "/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "[prof-pf] " + doc + "\nSummarize in one word."}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                },
            )
        elif args.mode == "c4":
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        post_json,
                        base + "/v1/chat/completions",
                        {
                            "model": args.model,
                            "messages": [{"role": "user", "content": f"[prof-c4-{i}] Write a short Python ring buffer."}],
                            "max_tokens": 64,
                            "temperature": 0.0,
                            "chat_template_kwargs": {"reasoning_effort": "low"},
                        },
                    )
                    for i in range(4)
                ]
                for f in futs:
                    f.result()
        else:
            post_json(
                base + "/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "[prof-mix-c1] Explain MoE routing in detail."}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                },
            )
            doc = ("harbor lantern meadow copper violet signal orchard granite ember willow " * 400)
            post_json(
                base + "/v1/chat/completions",
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "[prof-mix-pf] " + doc + "\nOne word."}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                },
            )
    finally:
        post_json(base + "/stop_profile")
    print(f"PROFILE_DRIVE_OK mode={args.mode}")


if __name__ == "__main__":
    main()
