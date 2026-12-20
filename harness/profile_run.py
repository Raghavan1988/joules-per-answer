"""
harness/profile_run.py — PURPOSE
================================
Runbook Step 6a: profile ONE serving configuration (default: stock vLLM = config A) on the frozen trace, to find
where decode time goes before choosing a kernel target. This is NOT an energy measurement: the profiler adds
overhead, so nothing here is ever compared with judged J/correct numbers.

What one profile run does (same safety rails as harness/run.py):
  1. Take the GPU file lock, check the machine state (AC, CPU profile, 115 W limit), check the GPU is idle, reset clocks.
  2. Start `vllm serve` (the frozen baseline command, plus `--profiler-config {"profiler":"cuda"}` which only adds
     the /start_profile and /stop_profile endpoints) UNDER Nsight Systems:
        nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node ...
     vLLM's 'cuda' profiler calls cudaProfilerStart/Stop when those endpoints are hit, so nsys records only the
     window we choose. --cuda-graph-trace=node makes every kernel inside a CUDA graph visible (vLLM replays decode
     steps as CUDA graphs, which would otherwise show up as one opaque graph launch).
  3. Warm up, then replay the frozen trace on its schedule. Profile the steady-state window
     [t0 + WINDOW_START_S, t0 + WINDOW_START_S + WINDOW_S]. During the WHOLE replay, poll /metrics every 0.1 s for
     vllm:num_requests_running / waiting: that is the real decode batch size distribution the trace produces.
  4. Stop the server (nsys writes the report on exit), reset clocks, check the machine state again.
  5. Export the kernel summary with `nsys stats` and write a summary JSON line to results/profile.jsonl
     (kind "profile": the judge and the tuner ignore it).

Outputs in results/raw/profile-<label>-<ts>/:
  profile.nsys-rep (git-ignored, large)  kern_sum.csv  running.csv  outputs.jsonl  samples.csv  cmd.txt  server.log

Usage (repo root, venv active, nothing else on the GPU):
    python -m harness.profile_run                       # stock vLLM, primary trace
    python -m harness.profile_run --clock 1200 --label clk1200
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import datetime as dt
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from harness import client, gpu
from harness.config import DEFAULT_PORT, Config, vllm_command
from harness.energy import Nvml, Sampler, write_samples_csv
from harness.run import (DEFAULT_TRACE, REPO, find_vllm_bin, load_trace, log, sha256_file, stop_server,
                         vllm_version, wait_healthy)

WINDOW_START_S = 30.0       # skip the ramp-up at the start of the trace
WINDOW_S = 60.0             # 60 s of steady-state serving is plenty of decode steps
METRICS_PERIOD_S = 0.1
NSYS = shutil.which("nsys") or "/usr/local/cuda/bin/nsys"
NSYS_ARGS = ["profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
             "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true"]


def _scrape(text: str, name: str) -> float | None:
    """Sum of every series of a Prometheus gauge/counter called `name` in /metrics text."""
    tot, seen = 0.0, False
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith(name + "_") and " " in line:
            tot += float(line.rsplit(" ", 1)[1])
            seen = True
    return tot if seen else None


async def _replay_and_profile(base_url: str, items: list[dict], st: dict) -> None:
    """Replay the trace; start/stop the profiler at fixed offsets from t0; poll /metrics throughout."""
    import httpx

    t0_set = asyncio.Event()

    def on_t0(t0):
        st["t0"] = t0
        t0_set.set()

    async def control():
        await t0_set.wait()
        async with httpx.AsyncClient(timeout=60) as c:
            await asyncio.sleep(max(0.0, st["t0"] + WINDOW_START_S - time.monotonic()))
            st["prof_start"] = time.monotonic()
            (await c.post(base_url + "/start_profile")).raise_for_status()
            await asyncio.sleep(max(0.0, st["t0"] + WINDOW_START_S + WINDOW_S - time.monotonic()))
            (await c.post(base_url + "/stop_profile")).raise_for_status()
            st["prof_stop"] = time.monotonic()

    async def poll(done: asyncio.Event):
        await t0_set.wait()
        rows = st.setdefault("running", [])
        async with httpx.AsyncClient(timeout=5) as c:
            while not done.is_set():
                t = time.monotonic()
                try:
                    txt = (await c.get(base_url + "/metrics")).text
                    rows.append((t - st["t0"], _scrape(txt, "vllm:num_requests_running"),
                                 _scrape(txt, "vllm:num_requests_waiting"),
                                 _scrape(txt, "vllm:generation_tokens_total")))
                except Exception as e:                      # a missed poll is not fatal; count it
                    st["poll_errors"] = st.get("poll_errors", 0) + 1
                    st["last_poll_error"] = repr(e)
                await asyncio.sleep(max(0.0, METRICS_PERIOD_S - (time.monotonic() - t)))

    done = asyncio.Event()
    poller = asyncio.create_task(poll(done))
    ctl = asyncio.create_task(control())
    _, st["outputs"] = await client.replay(base_url, items, None, on_t0=on_t0)
    await ctl
    done.set()
    await poller


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Nsight Systems profile of one serving config (Step 6a).")
    p.add_argument("--trace", default=str(DEFAULT_TRACE))
    p.add_argument("--clock", type=int, default=None, help="lock graphics clock (MHz); default: stock clocks")
    p.add_argument("--label", default="stock")
    p.add_argument("--quant", default=None, help="e.g. fp8 (vLLM online dynamic FP8)")
    p.add_argument("--model", default=None, help="e.g. Qwen/Qwen3-4B-AWQ")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--extra", nargs=argparse.REMAINDER, help="extra raw args for vllm serve (must be last)")
    a = p.parse_args(argv)

    cfg = Config(clock_mhz=a.clock, quant=a.quant, label=f"profile-{a.label}",
                 extra_args=[*(a.extra or []), "--profiler-config", json.dumps({"profiler": "cuda"})])
    if a.model:
        cfg.model = a.model
    trace = Path(a.trace)
    items, _ = load_trace(trace)
    ts = dt.datetime.now()
    raw = REPO / "results" / "raw" / f"profile-{a.label}-{ts:%Y%m%d-%H%M%S}"
    raw.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{a.port}"
    rec = {"kind": "profile", "run_id": raw.name, "timestamp": ts.isoformat(timespec="seconds"),
           "vllm_version": vllm_version(), "trace_path": str(trace.relative_to(REPO)),
           "trace_sha256": sha256_file(trace), "config": dataclasses.asdict(cfg), "window_start_s": WINDOW_START_S,
           "window_s": WINDOW_S, "nsys": NSYS, "nsys_args": NSYS_ARGS,
           "notes": "profiler overhead: energy/latency here are NOT comparable with judged runs"}
    st: dict = {}
    with gpu.gpu_lock():
        nvml = Nvml(0)
        rec["gpu_name"] = nvml.name
        rec["machine_state_before"] = gpu.check_machine_state(nvml, "before")
        gpu.assert_gpu_idle(nvml)
        with gpu.locked_clocks(a.clock):
            cmd = [NSYS, *NSYS_ARGS, "-o", str(raw / "profile"),
                   *vllm_command(cfg, port=a.port, vllm_bin=find_vllm_bin())]
            (raw / "cmd.txt").write_text(" ".join(cmd) + "\n")
            log(f"starting server under nsys: {' '.join(cmd)}")
            logf = open(raw / "server.log", "w")
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
            sampler = None
            try:
                rec["server_startup_s"] = wait_healthy(proc, base_url, raw / "server.log")
                client.warmup(base_url)
                sampler = Sampler(nvml, period_s=0.1)
                sampler.start()
                log(f"replaying {len(items)} requests; profiling t0+{WINDOW_START_S:.0f}s for {WINDOW_S:.0f}s")
                asyncio.run(_replay_and_profile(base_url, items, st))
            finally:
                samples = sampler.stop() if sampler else []
                write_samples_csv(raw / "samples.csv", samples)
                with open(raw / "outputs.jsonl", "w") as f:
                    for o in st.get("outputs", []):
                        f.write(json.dumps(o) + "\n")
                with open(raw / "running.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t_rel_s", "running", "waiting", "generation_tokens_total"])
                    w.writerows(st.get("running", []))
                log("stopping server (nsys writes the report on exit; this can take a few minutes)")
                stop_server(proc, nvml, grace_s=600.0)
                logf.close()
        rec["machine_state_after"] = gpu.check_machine_state(nvml, "after")

    # ---- summaries -------------------------------------------------------------------------------------------------
    rep = raw / "profile.nsys-rep"
    if not rep.exists():
        raise SystemExit(f"nsys report missing: {rep} (see {raw / 'server.log'})")
    subprocess.run([NSYS, "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                    "--output", str(raw / "kern"), str(rep)], check=True, capture_output=True)
    rec["n_errors"] = sum(1 for o in st["outputs"] if o.get("error"))
    rec["poll_errors"] = st.get("poll_errors", 0)
    win = [r for r in st.get("running", [])
           if r[1] is not None and WINDOW_START_S <= r[0] <= WINDOW_START_S + WINDOW_S]
    if win:
        run = sorted(r[1] for r in win)
        rec["window_running_mean"] = sum(run) / len(run)
        rec["window_running_p10_p50_p90"] = [run[int(q * (len(run) - 1))] for q in (0.1, 0.5, 0.9)]
        rec["window_waiting_max"] = max(r[2] or 0 for r in win)
        rec["window_tokens"] = win[-1][3] - win[0][3]
        rec["window_tokens_per_s"] = rec["window_tokens"] / (win[-1][0] - win[0][0])
    rec["kern_sum_csv"] = str((raw / "kern_cuda_gpu_kern_sum.csv").relative_to(REPO))
    rec["prof_window_actual_s"] = st.get("prof_stop", 0) - st.get("prof_start", 0)
    with open(REPO / "results" / "profile.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"done: {rec.get('window_running_mean', float('nan')):.1f} running on average in the window, "
        f"{rec.get('window_tokens_per_s', float('nan')):.0f} tok/s, errors={rec['n_errors']}; report {rep}")


if __name__ == "__main__":
    main()
