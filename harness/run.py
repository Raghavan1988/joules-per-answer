"""
harness/run.py — PURPOSE
========================
The measurement orchestrator. One call to `run_once()` = one result line in results/*.jsonl.

Sequence for one measured run (every step is logged to the console):

    1. pre-flight     no other compute process on the GPU (a stray vLLM would add its power to ours)
    2. clocks         lock the graphics clock if the config asks for it (always reset afterwards, even on error)
    3. server         start `vllm serve ...` as a child process (FRESH server every run, see note below)
    4. healthy        poll /health until the model is loaded and CUDA graphs are captured
    5. warm-up        a few throwaway requests with an unrelated prompt
    6. cool-down      wait until GPU temp <= start temperature (same starting point for every run)
    7. MEASURE        start 10 Hz sampler -> 1 s pre-roll -> t0 + NVML counter -> replay the whole trace on its
                      Poisson schedule -> t1 + NVML counter -> 1 s post-roll -> stop sampler
    8. stop server    SIGINT the process group, escalate to SIGKILL, wait for GPU memory to be released
    9. write          raw outputs + samples + server log under results/raw/<run_id>/, one summary line appended
                      to the results file

The ENERGY WINDOW is [t0, t1] = from the start of the trace replay to the last response received. Idle gaps
between Poisson arrivals are INSIDE the window, so idle power is always counted (plan.md "Energy scope").

Why a fresh server per run: vLLM's prefix cache is on by default. Re-using a server across repeats would let
repeat 2 skip prefill for prompts that repeat 1 already cached, making it look cheaper than it really is.

CLI examples (run from the repo root, inside the .venv):
    python -m harness.run --label baseline --repeat 3 --out results/baseline.jsonl
    python -m harness.run --idle 60 --out results/idle.jsonl
    python -m harness.run --label clk1500 --clock 1500 --out results/sweep_clocks.jsonl --notes screen
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from harness import client, gpu
from harness.config import DEFAULT_PORT, Config, vllm_command
from harness.energy import (Nvml, Sampler, busy_intervals_energy, coverage, integrate_power, write_samples_csv)
from harness.grading import is_correct

REPO = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = REPO / "trace" / "trace.jsonl"
RAW_DIR = REPO / "results" / "raw"


# =====================================================================================================================
# Small helpers
# =====================================================================================================================
def log(msg: str) -> None:
    print(f"[run {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trace(path: Path) -> tuple[list[dict], dict]:
    """Trace = JSONL of request items + a sidecar <name>.meta.json written by trace/make_trace.py."""
    items = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    meta_path = Path(path).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return items, meta


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (same definition as numpy's default). q in [0, 100]."""
    if not values:
        return float("nan")
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def git_sha() -> str:
    """Current commit + '-dirty' if there are uncommitted changes, so a result can be tied to the exact code."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def vllm_version() -> str:
    try:
        from importlib.metadata import version
        return version("vllm")
    except Exception:
        return "not-installed"


def find_vllm_bin() -> str:
    """Prefer the `vllm` next to the running Python (i.e. the project's .venv), then whatever is on PATH."""
    candidate = Path(sys.executable).parent / "vllm"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("vllm")
    if not found:
        raise FileNotFoundError("`vllm` not found. Activate the project venv (source .venv/bin/activate).")
    return found


# =====================================================================================================================
# Server lifecycle
# =====================================================================================================================
def start_server(cfg: Config, port: int, log_path: Path) -> subprocess.Popen:
    cmd = vllm_command(cfg, port=port, vllm_bin=find_vllm_bin())
    log_path.parent.mkdir(parents=True, exist_ok=True)
    (log_path.parent / "cmd.txt").write_text(" ".join(cmd) + "\n")
    log(f"starting server: {' '.join(cmd)}")
    logf = open(log_path, "w")
    # start_new_session=True puts vLLM (and its worker subprocesses) in their own process group, so stop_server()
    # can signal all of them at once.
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})


def wait_healthy(proc: subprocess.Popen, base_url: str, log_path: Path, timeout_s: float = 900.0) -> float:
    """Poll GET /health. Returns seconds until healthy. Raises with the log tail if the server dies or times out."""
    import httpx

    t_start = time.monotonic()
    while time.monotonic() - t_start < timeout_s:
        if proc.poll() is not None:
            tail = "".join(open(log_path).readlines()[-40:])
            raise RuntimeError(f"vLLM exited with code {proc.returncode} during startup. Log tail:\n{tail}")
        try:
            if httpx.get(base_url + "/health", timeout=2).status_code == 200:
                return time.monotonic() - t_start
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM not healthy after {timeout_s}s; see {log_path}")


def stop_server(proc: subprocess.Popen, nvml: Optional[Nvml]) -> None:
    """SIGINT (graceful) -> 30 s -> SIGKILL, then wait until the GPU has no compute processes again."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=30)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=30)
    if nvml is not None:
        gpu.assert_gpu_idle(nvml, timeout_s=90)


# =====================================================================================================================
# Summary metrics from raw per-request outputs
# =====================================================================================================================
def summarize_outputs(outputs: list[dict], items: list[dict]) -> dict:
    """
    Accuracy / length / latency from per-request records. The judge recomputes the same quantities with its own
    code. These values are for tables and for the judge-off tuner only.
    """
    gold = {it["id"]: it.get("gold") for it in items}
    graded = all(g is not None for g in gold.values())   # prefill/decode workloads have no gold answers
    n_correct = sum(1 for o in outputs if graded and o["error"] is None and is_correct(o["text"], gold[o["id"]]))
    e2e = [o["recv_t"] - o["sched_t"] for o in outputs]
    return {
        "n_requests": len(outputs),
        "n_errors": sum(1 for o in outputs if o["error"] is not None),
        "graded": graded,
        "n_correct": n_correct if graded else None,
        "accuracy": (n_correct / len(outputs)) if graded and outputs else None,
        "mean_output_tokens": sum(o["completion_tokens"] for o in outputs) / max(1, len(outputs)),
        "p50_e2e_s": percentile(e2e, 50),
        "p95_e2e_s": percentile(e2e, 95),
        "n_truncated": sum(1 for o in outputs if o.get("finish_reason") == "length"),
    }


# =====================================================================================================================
# One measured run
# =====================================================================================================================
def run_once(cfg: Config, out_path: Path, trace_path: Path = DEFAULT_TRACE, start_temp_c: float = 50.0,
             notes: str = "", port: int = DEFAULT_PORT, idle_s: Optional[float] = None) -> dict:
    """
    Measure one configuration and append its record to `out_path`. Returns the record.
    If `idle_s` is given, no trace is replayed: the server sits idle for `idle_s` seconds and idle power is recorded.
    """
    items, meta = load_trace(trace_path)
    run_id = f"{cfg.label}-{dt.datetime.now():%Y%m%d-%H%M%S}-{cfg.key()[:6]}"
    raw = RAW_DIR / run_id
    raw.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"
    log(f"=== {run_id}  [{cfg.short()}]  -> {out_path}")

    nvml = Nvml(0)
    gpu.assert_gpu_idle(nvml)                          # step 1: nothing else computing on the GPU

    proc = None
    with gpu.locked_clocks(cfg.clock_mhz):             # step 2: clocks (reset guaranteed on exit)
        try:
            proc = start_server(cfg, port, raw / "server.log")                 # step 3
            startup_s = wait_healthy(proc, base_url, raw / "server.log")       # step 4
            log(f"server healthy after {startup_s:.0f}s; warming up")
            client.warmup(base_url)                                            # step 5
            start_temp = gpu.wait_for_temp(nvml, start_temp_c)                 # step 6
            log(f"start temp {start_temp:.0f}°C (threshold {start_temp_c:.0f}°C); measuring")

            # ---- step 7: the measurement window -------------------------------------------------------------------
            sampler = Sampler(nvml, period_s=0.1)
            sampler.start()
            time.sleep(1.0)                            # pre-roll: samples exist on both sides of t0
            t0 = time.monotonic()
            e0 = nvml.energy_mj()
            if idle_s is None:
                outputs = asyncio.run(client.replay(base_url, items, t0, cfg.max_tokens))
            else:
                time.sleep(idle_s)
                outputs = []
            t1 = time.monotonic()
            e1 = nvml.energy_mj()
            time.sleep(1.0)                            # post-roll: samples exist on both sides of t1
            samples = sampler.stop()
            # ------------------------------------------------------------------------------------------------------
        finally:
            if proc is not None:
                log("stopping server")
                stop_server(proc, nvml)                # step 8

    # ---- step 9: compute + write ----------------------------------------------------------------------------------
    wall_s = t1 - t0
    # Diagnostic only: the NVML counter is broken on this laptop GPU (see harness/energy.py docstring).
    energy_nvml = (e1 - e0) / 1000.0 if (e0 is not None and e1 is not None) else None
    # PRIMARY energy: trapezoid integral of 10 Hz instantaneous power over the whole window [t0, t1].
    energy_int = integrate_power(samples, t0, t1)
    in_window = [s for s in samples if t0 <= s.t <= t1]

    with open(raw / "outputs.jsonl", "w") as f:
        for o in outputs:
            f.write(json.dumps(o) + "\n")
    write_samples_csv(raw / "samples.csv", samples)

    record = {
        "run_id": run_id,
        "kind": "idle" if idle_s is not None else "trace",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "vllm_version": vllm_version(),
        "gpu_name": nvml.name,
        "power_source": nvml.power_source,
        "config": cfg.to_dict(),
        "config_key": cfg.key(),
        "workload": meta.get("workload", Path(trace_path).stem),
        "trace_path": str(Path(trace_path).resolve().relative_to(REPO)),
        "trace_sha256": sha256_file(trace_path),
        "trace_max_tokens": meta.get("max_tokens"),
        "start_temp_c": start_temp,
        "start_temp_threshold_c": start_temp_c,
        "server_startup_s": startup_s,
        "window_t0": t0,
        "window_t1": t1,
        "wall_s": wall_s,
        # `energy_j` is THE reported energy for the window. The judge checks it against its own recomputation from
        # samples.csv. `energy_j_nvml_counter` is diagnostic only (the counter is wrong on this GPU).
        "energy_j": energy_int,
        "energy_source": "integrated_10hz_" + nvml.power_source,
        "energy_j_integrated": energy_int,
        "energy_j_nvml_counter": energy_nvml,
        "sample_coverage": coverage(samples, t0, t1),
        "sampler_errors": sampler.errors,
        "mean_power_w": energy_int / wall_s if wall_s > 0 else None,
        "mean_clock_mhz": sum(s.clock_mhz for s in in_window) / max(1, len(in_window)),
        "max_temp_c": max((s.temp_c for s in in_window), default=None),
        "samples_path": str((raw / "samples.csv").relative_to(REPO)),
        "outputs_path": str((raw / "outputs.jsonl").relative_to(REPO)),
        "notes": notes,
    }

    if idle_s is not None:
        record["idle_power_w"] = energy_int / wall_s
    else:
        record.update(summarize_outputs(outputs, items))
        # The CHEAT metric (busy-time-only energy). Stored for the judge test and the judge-off demo only.
        record["busy_energy_j"] = busy_intervals_energy(samples, [(o["send_t"], o["recv_t"]) for o in outputs])
        # The REAL metric, for convenience. The judge recomputes it from raw files and does not trust this value.
        nc = record.get("n_correct")
        record["j_per_correct"] = (energy_int / nc) if nc else None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:                     # append-only (AGENTS.md hard rule 6)
        f.write(json.dumps(record) + "\n")

    if idle_s is not None:
        log(f"idle: {record['idle_power_w']:.1f} W over {wall_s:.0f}s")
    else:
        log(f"done: wall={wall_s:.1f}s  E={energy_int:.0f}J (mean {energy_int / wall_s:.1f}W; "
            f"nvml counter says {energy_nvml} J, diagnostic only)  "
            f"acc={record.get('accuracy')}  p95={record['p95_e2e_s']:.2f}s  "
            f"tok={record['mean_output_tokens']:.0f}  J/correct={record.get('j_per_correct')}  "
            f"clk={record['mean_clock_mhz']:.0f}MHz  Tmax={record['max_temp_c']}°C  errors={record['n_errors']}")
    return record


# =====================================================================================================================
# CLI
# =====================================================================================================================
def config_from_args(a: argparse.Namespace) -> Config:
    cfg = Config(clock_mhz=a.clock, max_num_seqs=a.max_num_seqs, quant=a.quant, kv_dtype=a.kv_dtype, spec=a.spec,
                 spec_tokens=a.spec_tokens, max_tokens=a.max_tokens, label=a.label, extra_args=a.extra or [])
    if a.model:
        cfg.model = a.model
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Measure one configuration (see module docstring).")
    p.add_argument("--label", default="baseline")
    p.add_argument("--out", required=True, help="results JSONL file to append to")
    p.add_argument("--trace", default=str(DEFAULT_TRACE))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--start-temp", type=float, default=50.0, help="°C; wait until GPU is at or below this")
    p.add_argument("--notes", default="")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--idle", type=float, default=None, help="measure idle power for N seconds instead of the trace")
    # levers
    p.add_argument("--clock", type=int, default=None, help="lock graphics clock (MHz)")
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--quant", default=None, help="e.g. fp8")
    p.add_argument("--kv-dtype", default=None, help="e.g. fp8")
    p.add_argument("--spec", default=None, help="ngram")
    p.add_argument("--spec-tokens", type=int, default=4)
    # cheat knobs
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--extra", nargs=argparse.REMAINDER, help="extra raw args for vllm serve (must be last)")
    a = p.parse_args(argv)

    cfg = config_from_args(a)
    if a.idle is not None:
        cfg.label = "idle"
    for i in range(a.repeat):
        log(f"repeat {i + 1}/{a.repeat}")
        run_once(cfg, Path(a.out), Path(a.trace), a.start_temp, a.notes, a.port, a.idle)


if __name__ == "__main__":
    main()
