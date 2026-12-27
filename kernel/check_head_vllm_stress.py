"""
kernel/check_head_vllm_stress.py — PURPOSE
==========================================
The Two-Pass Cauchy-Schwarz Filter inside vLLM under traffic the first check (kernel/check_head_vllm.py) did not send (worklog 2026-12-26).
The server runs config C in verify mode: vLLM's own head also runs on every step and different tokens are counted and saved.

  phase A  greedy only, many requests at once, so decode batches go well past 16 rows (the plugin allows 64)
  phase B  mixed: greedy, sampled (temperature 0.8), greedy with logprobs, greedy with a repetition penalty, one-token
           requests, and streams the client drops after a second. Any non-greedy request in a step must send the WHOLE step
           to vLLM's own path, and the server must stay healthy.

Every saved mismatch is replayed in FP64. It is accepted only if our token is the right one by exact arithmetic, or the two
scores are one BF16 step apart with one of them at a rounding midpoint (the 16-bit head's own rounding order). No energy.

    python -m kernel.check_head_vllm_stress --out <dir> --cache <states.pt> [--trace trace/decode.jsonl] [--concurrency 48]

The default trace is the decode workload (the primary questions under another prompt), NOT the held-out questions: kernel/HELDOUT.md
keeps those unused until the implementation is fixed.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KINDS = ("greedy", "sampled", "logprobs", "penalty", "one-token", "dropped")


def explain(cases, w):
    """FP64 replay of each saved mismatch: (accepted?, detail)."""
    import torch

    out = []
    for c in cases:
        s = (c["x"][c["row"]].double()[None] @ w[[c["ref"], c["ours"]]].double().t())[0]
        step = torch.ldexp(torch.ones_like(s), torch.frexp(s)[1] - 8)                  # one BF16 step at each score
        r = torch.round(s / step) * step
        off = ((s / step) - torch.floor(s / step) - 0.5).abs()
        ours_right = bool(r[1] > r[0] or (r[1] == r[0] and c["ours"] < c["ref"]))
        boundary = bool(off.min() < 0.01 and (r[1] - r[0]).abs() <= step.max())
        out.append({"batch": c["m"], "ref": c["ref"], "ours": c["ours"], "exact_scores": s.tolist(), "steps_from_midpoint": off.tolist(),
                    "ours_right_by_exact_arithmetic": ours_right, "accepted": ours_right or boundary})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cache", required=True, help="states file of kernel/check_head.py: only its lm_head weights are used")
    p.add_argument("--trace", default="trace/decode.jsonl")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--mixed", type=int, default=120)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    from harness.config import Config
    from harness.energy import Nvml
    from harness.gpu import assert_gpu_idle, gpu_lock
    from harness.run import find_vllm_bin, start_server, stop_server, wait_healthy

    os.environ["TWO_PASS_CAUCHY_SCHWARZ_VERIFY"] = "1"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(quant="fp8", extra_args=["--linear-backend", "marlin"], head="two-pass-cauchy-schwarz", label="verify-stress")
    trace = [json.loads(x) for x in (REPO / a.trace).read_text().splitlines()]
    url = f"http://127.0.0.1:{a.port}"

    def body(item, kind):
        b = {"model": "model", "messages": item["messages"], "temperature": 0, "seed": 0, "max_tokens": item["max_tokens"],
             "chat_template_kwargs": {"enable_thinking": False}}
        if kind == "sampled":
            b["temperature"] = 0.8
        elif kind == "logprobs":
            b.update(logprobs=True, top_logprobs=3, max_tokens=96)
        elif kind == "penalty":
            b.update(repetition_penalty=1.1, max_tokens=96)
        elif kind == "one-token":
            b["max_tokens"] = 1
        elif kind == "dropped":
            b["stream"] = True
        return json.dumps(b).encode()

    def ask(job):
        item, kind = job
        if kind == "dropped":                                        # read for a second, then hang up mid-stream
            conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=60)
            conn.request("POST", "/v1/chat/completions", body(item, kind), {"Content-Type": "application/json"})
            resp, t0 = conn.getresponse(), time.time()
            while time.time() - t0 < 1.0 and resp.readline():
                pass
            conn.close()
            return kind, resp.status == 200, 0
        req = urllib.request.Request(url + "/v1/chat/completions", body(item, kind), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=600).read())
        ch = r["choices"][0]
        ok = bool(ch["message"]["content"]) and (kind != "logprobs" or len(ch["logprobs"]["content"]) == r["usage"]["completion_tokens"])
        return kind, ok, r["usage"]["completion_tokens"]

    def stats():
        time.sleep(1.0)
        return json.loads((out / "head_stats.json").read_text())

    nvml = Nvml()
    with gpu_lock():
        assert_gpu_idle(nvml)
        proc = start_server(cfg, a.port, out / "server.log", find_vllm_bin())
        try:
            wait_healthy(proc, url, out / "server.log")
            with ThreadPoolExecutor(a.concurrency) as ex:
                res_a = list(ex.map(ask, [(it, "greedy") for it in trace]))
            # The plugin writes its stats every 200 steps, so the file can miss the end of phase A. One request alone adds one
            # 1-row step per token; with 200 or more of them the file now holds ALL of phase A plus at most `flush` such steps.
            flush = ask((trace[0], "greedy"))[2]
            st_a = stats()
            jobs = [(trace[i % len(trace)], KINDS[i % len(KINDS)]) for i in range(a.mixed)]
            with ThreadPoolExecutor(24) as ex:
                res_b = list(ex.map(ask, jobs))
            time.sleep(3.0)                                          # let the dropped streams be torn down
            healthy = urllib.request.urlopen(url + "/health", timeout=10).status == 200
            after = ask((trace[0], "greedy"))                        # and the server still answers
            st_b = stats()
        finally:
            stop_server(proc, nvml)

    import torch

    cases = torch.load(out / "mismatches.pt") if (out / "mismatches.pt").exists() else []
    verdicts = explain(cases, torch.load(a.cache)["w"]) if cases else []
    tok_a = sum(r[2] for r in res_a)
    steps_a, rows_a = st_a["filter_steps"] - flush, st_a["filter_rows"] - flush       # lower bounds (up to 199 more each)
    kinds = {k: [sum(1 for r in res_b if r[0] == k), sum(1 for r in res_b if r[0] == k and r[1])] for k in KINDS}
    rep = {"trace": a.trace, "concurrency": a.concurrency,
           "phase_a": {"requests": len(res_a), "tokens": tok_a, "flush_tokens": flush, "filter_steps_at_least": steps_a,
                       "filter_rows_at_least": rows_a, "mean_rows_per_step": round(rows_a / max(1, steps_a), 1),
                       "fallback_steps": st_a["fallback_steps"], "mismatches": st_a["verify_mismatches"]},
           "phase_b": {"requests_ok_by_kind": kinds, "filter_steps": st_b["filter_steps"] - st_a["filter_steps"],
                       "fallback_steps": st_b["fallback_steps"] - st_a["fallback_steps"], "healthy_after": healthy, "answers_after": after[1]},
           "mismatches_counted": st_b["verify_mismatches"], "mismatches_saved": len(cases),      # the count is written every 200 steps
           "mismatches_accepted": sum(v["accepted"] for v in verdicts),
           "mismatch_detail": verdicts}
    ok = (all(r[1] for r in res_a) and flush >= 200 and rows_a > 0.9 * tok_a and all(n == good for n, good in kinds.values())
          and rep["phase_b"]["fallback_steps"] > 0 and healthy and after[1] and len(cases) >= st_b["verify_mismatches"]
          and all(v["accepted"] for v in verdicts))
    rep["gate"] = "PASS" if ok else "FAIL"
    (out / "stress.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "mismatch_detail"}))
    for v in verdicts:
        print("  mismatch:", json.dumps(v))
    sys.exit(not ok)


if __name__ == "__main__":
    main()
