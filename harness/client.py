"""
harness/client.py — PURPOSE
===========================
Replays the fixed request trace against a running vLLM server, ON SCHEDULE, and records per-request timing.

Open-loop load: each request is sent at its scheduled time (t0 + arrival_s from the trace), whether or not
earlier requests have finished. There is NO client-side concurrency limit. That way the offered load is identical
for every configuration, and a slow config shows up as higher latency (which the judge checks), not as a quietly
lighter workload.

For every request we record:
  sched_t   scheduled send time (monotonic s)       -> latency is measured from HERE, so client lag cannot hide
  send_t    actual send time                           server slowness
  recv_t    time the full (non-streamed) response arrived
  text, completion_tokens, finish_reason, error

The judge re-reads these records from results/raw/<run_id>/outputs.jsonl and recomputes latency, length and
accuracy itself.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

# Every request uses the same sampling settings: greedy decoding (temperature 0), fixed seed, thinking OFF.
# `chat_template_kwargs.enable_thinking=False` is how Qwen3 thinking mode is turned off through vLLM's
# OpenAI-compatible chat endpoint.
BASE_SAMPLING = {
    "temperature": 0.0,
    "seed": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}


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
    send_t = time.monotonic()
    rec = {"id": item["id"], "sched_t": sched_t, "send_t": send_t, "recv_t": None, "text": None,
           "completion_tokens": 0, "prompt_tokens": 0, "finish_reason": None, "error": None}
    try:
        r = await client.post(url, json=build_payload(item, max_tokens_override))
        rec["recv_t"] = time.monotonic()
        r.raise_for_status()
        data = r.json()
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


async def replay(base_url: str, items: list[dict], t0: float, max_tokens_override: Optional[int] = None,
                 timeout_s: float = 900.0) -> list[dict]:
    """
    Fire every trace item at t0 + arrival_s. Returns per-request records in trace order.
    `t0` is chosen by the caller (run.py) so that it is the exact start of the energy window.
    """
    import httpx  # imported here so that unit tests of build_payload() do not need httpx

    # max_connections=None: no client-side cap on in-flight requests (open-loop load, see module docstring).
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        url = base_url.rstrip("/") + "/v1/chat/completions"
        tasks = [_one_request(client, url, it, t0, max_tokens_override) for it in items]
        return await asyncio.gather(*tasks)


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
            c.post(base_url.rstrip("/") + "/v1/chat/completions", json=body).raise_for_status()
