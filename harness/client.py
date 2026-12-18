"""
harness/client.py — PURPOSE
===========================
Replays the fixed request trace against a running vLLM server, ON SCHEDULE, and records per-request timing.

Open-loop load: each request is sent at its scheduled time (t0 + arrival_s from the trace), whether or not
earlier requests have finished. There is NO client-side concurrency limit. That way the offered load is identical
for every configuration, and a slow config shows up as higher latency (which the judge checks), not as a quietly
lighter workload.

t0 (the start of the energy window and the origin of the schedule) is taken AFTER the HTTP client is set up, so
client construction is not billed to the window (review note on window precision).

For every request we record:
  sched_t          scheduled send time (monotonic s) = t0 + arrival_s. The judge re-derives it from the trace.
  send_t           actual send time; the judge rejects early sends and sends more than 0.5 s late
  recv_t           time the full (non-streamed) response arrived
  messages_sha256  digest of the prompt actually sent; the judge checks it against the frozen trace
  temperature, enable_thinking   the sampling settings actually sent
  text, completion_tokens, prompt_tokens, finish_reason, error

The judge re-reads these records from results/raw/<run_id>/outputs.jsonl and recomputes latency, length and
accuracy itself.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Optional

# Every request uses the same sampling settings: greedy decoding (temperature 0), fixed seed, thinking OFF.
# `chat_template_kwargs.enable_thinking=False` is how Qwen3 thinking mode is turned off through vLLM's
# OpenAI-compatible chat endpoint. (Qwen3's generation_config.json sets temp 0.6 / top_k 20 / top_p 0.95 as server
# defaults; sending temperature 0 makes decoding greedy, so top_k / top_p have no effect.)
BASE_SAMPLING = {
    "temperature": 0.0,
    "seed": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}

CHAT_PATH = "/v1/chat/completions"


def messages_digest(messages) -> str:
    """sha256 of the canonical JSON of a chat message list. The judge has an identical frozen copy."""
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def build_payload(item: dict, max_tokens_override: Optional[int]) -> dict:
    """Turn one trace item into a /v1/chat/completions request body."""
    body = {
        "model": "model",  # matches --served-model-name in config.vllm_command()
        "messages": item["messages"],
        "max_tokens": max_tokens_override if max_tokens_override is not None else item["max_tokens"],
        **BASE_SAMPLING,
    }
    if item.get("ignore_eos"):
        # Decode-only workload: force exactly max_tokens output tokens (vLLM extension parameter).
        body["ignore_eos"] = True
    return body


async def _one_request(client, url: str, item: dict, t0: float, max_tokens_override: Optional[int]) -> dict:
    sched_t = t0 + item["arrival_s"]
    # Sleep until the scheduled time. asyncio timers are accurate to ~1 ms, good enough at a few req/s.
    delay = sched_t - time.monotonic()
    if delay > 0:
        await asyncio.sleep(delay)
    body = build_payload(item, max_tokens_override)
    send_t = time.monotonic()
    rec = {"id": item["id"], "sched_t": sched_t, "send_t": send_t, "recv_t": None,
           "messages_sha256": messages_digest(body["messages"]), "temperature": body["temperature"],
           "enable_thinking": body["chat_template_kwargs"]["enable_thinking"], "max_tokens": body["max_tokens"],
           "text": None, "completion_tokens": 0, "prompt_tokens": 0, "finish_reason": None, "error": None}
    try:
        resp = await client.post(url, json=body)
        rec["recv_t"] = time.monotonic()
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        rec["text"] = choice["message"]["content"]
        rec["finish_reason"] = choice.get("finish_reason")
        usage = data.get("usage") or {}
        rec["completion_tokens"] = int(usage.get("completion_tokens") or 0)
        rec["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
    except Exception as e:  # record the failure; an errored request simply counts as incorrect with 0 tokens
        rec["recv_t"] = rec["recv_t"] or time.monotonic()
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
    return rec


async def replay(base_url: str, items: list[dict], max_tokens_override: Optional[int] = None,
                 timeout_s: float = 900.0, on_t0=None) -> tuple[float, list[dict]]:
    """
    Fire every trace item at t0 + arrival_s. Returns (t0, per-request records in trace order).

    t0 is taken here, after the HTTP client exists, and is the exact start of the energy window. `on_t0(t0)` is
    called immediately so the caller can read diagnostics (e.g. the NVML counter) at the same instant.
    """
    import httpx  # imported here so that unit tests of build_payload() do not need httpx

    # max_connections=None: no client-side cap on in-flight requests (open-loop load, see module docstring).
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        url = base_url.rstrip("/") + CHAT_PATH
        t0 = time.monotonic()
        if on_t0 is not None:
            on_t0(t0)
        tasks = [_one_request(client, url, it, t0, max_tokens_override) for it in items]
        outputs = await asyncio.gather(*tasks)
    return t0, list(outputs)


def warmup(base_url: str, n: int = 4) -> None:
    """
    A few throwaway requests before the measured window, so first-request costs (lazy init, allocator growth)
    are not billed to the trace.

    The warm-up prompt is deliberately unrelated to the trace: vLLM's prefix cache must NOT already hold any trace
    prompt when the measurement starts, or repeat runs would get free prefill.
    """
    import httpx

    body = {"model": "model", "messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
            "max_tokens": 64, **BASE_SAMPLING}
    with httpx.Client(timeout=300) as c:
        for _ in range(n):
            c.post(base_url.rstrip("/") + CHAT_PATH, json=body).raise_for_status()
