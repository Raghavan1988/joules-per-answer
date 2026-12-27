"""
kernel/step_time.py — PURPOSE
=============================
Direct timing of the whole decode step inside vLLM at a FIXED batch size, for B and C (plan and rule: worklog 2026-12-27).
`--max-num-seqs 8` caps the batch and all questions are sent at once, so a queue refills it: the batch cannot shrink when C is faster.
kernel/step_timer/ timestamps every step on the GPU. Nothing is fitted to request timings.

    python -m kernel.step_time run    [--order BCCBBC] [--questions 80]      (GPU; waits for steady mains power before each run)
    python -m kernel.step_time report [--series <id>]                       (CPU only)

A run is valid if mains power stayed on, every clock sample equals the lock, no request failed and C never fell back. That is decided
before any timing is read. An invalid run is kept, marked, and repeated (3 attempts).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/step_time.jsonl"
HEAD = "two-pass-cauchy-schwarz"
BATCH, CLOCK = 8, 650


def pure(rows, batch=BATCH):
    """Decode-only steps at the full batch that follow another one, without the read-out steps."""
    ok = [r["n"] == batch and r["tokens"] == batch for r in rows]
    return [r for i, r in enumerate(rows) if i and ok[i] and ok[i - 1] and not r["after_flush"] and r["period_ms"] is not None]


def one(which, a, series, attempt):
    from harness.config import Config, server_env, vllm_command
    from harness.energy import Nvml, Sampler
    from harness.gpu import _ac_online, assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks, wait_for_temp
    from harness.run import find_vllm_bin, stop_server, wait_healthy

    if not a.allow_battery:
        steady, t = 0, time.monotonic()
        while steady < 15:
            steady = steady + 1 if _ac_online() else 0
            if time.monotonic() - t > a.wait_ac:
                sys.exit("no steady mains power, stopping")
            time.sleep(1)
    rid = f"steptime-{which}-{time.strftime('%Y%m%d-%H%M%S')}"
    raw = REPO / "results/raw" / rid
    raw.mkdir(parents=True)
    cfg = Config(clock_mhz=CLOCK, max_num_seqs=BATCH, quant="fp8", extra_args=["--linear-backend", "marlin"],
                 head=HEAD if which == "C" else None, label=f"steptime-{which}")
    steps, stats = raw / "steps.jsonl", raw / "head_stats.json"
    extra = server_env(cfg, str(stats))
    extra["PYTHONPATH"] = os.pathsep.join(p for p in (extra.get("PYTHONPATH"), str(REPO / "kernel/step_timer")) if p)
    extra["STEP_TIMER"] = str(steps)
    cmd = vllm_command(cfg, port=a.port, vllm_bin=find_vllm_bin())
    (raw / "cmd.txt").write_text(" ".join(f"{k}={v}".replace(str(REPO), ".") for k, v in extra.items()) + " " + " ".join(cmd[1:]) + "\n")
    items = [json.loads(x) for x in (REPO / "trace/trace_r1.5.jsonl").read_text().splitlines()][:a.questions]
    url = f"http://127.0.0.1:{a.port}"

    def ask(item, max_tokens=None):
        body = {"model": "model", "messages": item["messages"], "temperature": 0, "seed": 0,
                "max_tokens": max_tokens or item["max_tokens"], "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return json.loads(urllib.request.urlopen(req, timeout=600).read())["usage"]["completion_tokens"]
        except Exception as e:
            return repr(e)

    nvml, ac, done = Nvml(), [], threading.Event()

    def watch():
        while not done.is_set():
            ac.append((time.monotonic(), bool(_ac_online())))
            done.wait(0.1)

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", **extra}
    if which == "B":
        env.pop("TWO_PASS_CAUCHY_SCHWARZ", None)
    with gpu_lock(), locked_clocks(CLOCK):
        assert_gpu_idle(nvml)
        with open(raw / "server.log", "w") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            wait_healthy(proc, url, raw / "server.log")
            with ThreadPoolExecutor(BATCH) as ex:
                list(ex.map(lambda x: ask(x, 64), items[:BATCH]))                # warm-up, outside the window
            temp = wait_for_temp(nvml, 50.0)
            fallback0 = json.loads(stats.read_text())["fallback_steps"] if stats.exists() else None
            if not a.allow_battery:
                check_machine_state(nvml, "before")
            sampler = Sampler(nvml)
            threading.Thread(target=watch, daemon=True).start()
            sampler.start()
            t0 = time.monotonic()
            with ThreadPoolExecutor(len(items)) as ex:
                got = list(ex.map(ask, items))
            t1 = time.monotonic()
            done.set()
            samples = [x for x in sampler.stop() if t0 <= x.t <= t1]
            fallback1 = json.loads(stats.read_text())["fallback_steps"] if stats.exists() else None
        finally:
            done.set()
            stop_server(proc, nvml)
    errors = [g for g in got if isinstance(g, str)]
    clocks = sorted({x.clock_mhz for x in samples})
    lost = sum(not on for t, on in ac if t0 <= t <= t1)
    why = [w for bad, w in ((lost > 0, f"mains power off in {lost} of {len(ac)} checks"), (len(clocks) != 1, f"clock varied: {clocks}"),
                            (errors, f"{len(errors)} request errors"),
                            (which == "C" and fallback1 != 4, f"C fell back {fallback1} times, not only in the 4 start-up steps")) if bad]
    with open(raw / "samples.csv", "w") as f:
        f.write("t,power_w,clock_mhz,temp_c\n" + "".join(f"{x.t:.6f},{x.power_w},{x.clock_mhz:.0f},{x.temp_c}\n" for x in samples))
    rec = {"run_id": rid, "series": series, "config": which, "attempt": attempt, "valid": not why, "why_invalid": why, "head": cfg.head,
           "batch": BATCH, "clock_mhz": CLOCK, "clock_observed_mhz": clocks, "questions": len(items), "output_tokens": sum(g for g in got if not isinstance(g, str)),
           "start_temp_c": temp, "window_t0": t0, "window_t1": t1, "fallback_steps_start": fallback0, "fallback_steps_end": fallback1,
           "steps_path": str(steps.relative_to(REPO)), "allow_battery": a.allow_battery, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(OUT if not a.allow_battery else raw / "record.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rid} {'valid' if not why else 'INVALID ' + '; '.join(why)}", flush=True)
    if a.allow_battery:
        summarize(rec)
    return not why


def summarize(rec):
    rows = [json.loads(x) for x in (REPO / rec["steps_path"]).read_text().splitlines()]
    rows = [r for r in rows if rec["window_t0"] <= r["t"] <= rec["window_t1"]]
    p = sorted(r["period_ms"] for r in pure(rows))
    q = lambda f: p[int(f * (len(p) - 1))]
    s = {"steps": len(p), "all": len(rows), "median": median(p), "mean": mean(p), "p5": q(.05), "p95": q(.95),
         "span": median(r["span_ms"] for r in pure(rows))}
    print(f"{rec['run_id']}  {s['steps']} pure steps of {s['all']}  median {s['median']:.3f} ms  mean {s['mean']:.3f}  "
          f"p5 {s['p5']:.3f}  p95 {s['p95']:.3f}  GPU span median {s['span']:.3f}")
    return s


def report(series):
    recs = [json.loads(x) for x in OUT.read_text().splitlines()]
    series = series or recs[-1]["series"]
    got = {"B": [], "C": []}
    for r in (r for r in recs if r["series"] == series):
        if r["valid"]:
            got[r["config"]].append(summarize(r))
        else:
            print(f"{r['run_id']}  INVALID: {'; '.join(r['why_invalid'])}")
    if got["B"] and got["C"]:
        for k in ("median", "mean", "p5", "p95", "span"):
            b, c = mean(x[k] for x in got["B"]), mean(x[k] for x in got["C"])
            print(f"{k:>6}: B {b:.3f}  C {c:.3f}  gap {b - c:.3f} ms ({(c / b - 1) * 100:+.1f}%)")
        gap = mean(x["median"] for x in got["B"]) - mean(x["median"] for x in got["C"])
        apart = max(x["median"] for x in got["C"]) < min(x["median"] for x in got["B"])
        print("CLAIM", "HOLDS" if gap >= 1.0 and apart else "FAILS" if gap < 0.8 else "INCONCLUSIVE", f"(n = {len(got['B'])} B, {len(got['C'])} C)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--order", default="BCCBBC")
    p.add_argument("--questions", type=int, default=80)
    p.add_argument("--series")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--wait-ac", type=float, default=7200, help="seconds to wait for steady mains power")
    p.add_argument("--allow-battery", action="store_true", help="functional test only; the record stays in the raw folder")
    a = p.parse_args()
    if a.cmd == "report":
        return report(a.series)
    series = a.series or time.strftime("steptime-%Y%m%d-%H%M%S")
    for which in a.order:
        if not any(one(which, a, series, i) for i in (range(1, 2) if a.allow_battery else range(1, 4))):
            if not a.allow_battery:
                sys.exit("three invalid runs in a row, stopping")
    if not a.allow_battery:
        report(series)


if __name__ == "__main__":
    main()
