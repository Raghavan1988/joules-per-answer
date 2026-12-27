"""
kernel/check_head_vllm.py — PURPOSE
===================================
Correctness of the Two-Pass Cauchy-Schwarz Filter INSIDE vLLM (config C), on B's real FP8 hidden states. Starts the server with the plugin in verify
mode, where vLLM's own head also runs on every step and different tokens are counted, then sends the 200 primary questions, 8 at a time.
No energy is measured. PASS: zero different tokens and zero steps that fell back to vLLM's head.

    python -m kernel.check_head_vllm --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    from harness.config import Config
    from harness.energy import Nvml
    from harness.gpu import assert_gpu_idle, gpu_lock
    from harness.run import find_vllm_bin, start_server, stop_server, wait_healthy

    os.environ["TWO_PASS_CAUCHY_SCHWARZ_VERIFY"] = "1"
    out = Path(a.out)
    cfg = Config(quant="fp8", extra_args=["--linear-backend", "marlin"], head="two-pass-cauchy-schwarz", label="verify")
    trace = [json.loads(x) for x in (REPO / "trace/trace_r1.5.jsonl").read_text().splitlines()]
    url = f"http://127.0.0.1:{a.port}"

    def ask(item):
        body = {"model": "model", "messages": item["messages"], "temperature": 0, "seed": 0, "max_tokens": item["max_tokens"],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=300).read())["usage"]["completion_tokens"]

    nvml = Nvml()
    with gpu_lock():
        assert_gpu_idle(nvml)
        proc = start_server(cfg, a.port, out / "server.log", find_vllm_bin())
        try:
            wait_healthy(proc, url, out / "server.log")
            with ThreadPoolExecutor(8) as ex:
                tokens = sum(ex.map(ask, trace))
        finally:
            stop_server(proc, nvml)
    st = json.loads((out / "head_stats.json").read_text())
    print(f"{tokens} tokens served; {st}")
    ok = st["verify_mismatches"] == 0 and st["fallback_steps"] == 0 and st["filter_rows"] > 0.9 * tokens
    print("GATE", "PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
