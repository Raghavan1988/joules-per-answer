"""
harness/run.py — PURPOSE
========================
The measurement orchestrator. One call to `run_once()` = one ATTEMPT = exactly one line appended to a results file,
whether the attempt succeeded (`"status": "ok"`) or failed (`"status": "failed"`, with the stage and the error).

Sequence for one attempt (every step is logged to the console, and `failure_stage` records where it stopped):

    identity    capture trace hash, git sha, vLLM executable + version BEFORE anything runs
    lock        exclusive GPU file lock (no two harness runs at once)
    preflight   no other compute process on the GPU (a stray vLLM would add its power to ours; query errors refuse)
    clocks      reset, then lock if the config asks for it (always reset afterwards; a failed reset stops sweeps)
    server      start `vllm serve ...` as a child process in its own process group (FRESH server every run)
    healthy     poll /health until the model is loaded and CUDA graphs are captured
    warmup      a few throwaway requests with an unrelated prompt
    cooldown    wait until GPU temp <= start temperature (same starting point for every run)
    measure     start 10 Hz sampler -> 1 s pre-roll -> replay the whole trace on its Poisson schedule (t0 is the
                schedule origin, t1 the last response) -> 1 s post-roll -> stop sampler (ALWAYS, even on error) ->
                write raw outputs + samples IMMEDIATELY (before teardown, so a cleanup failure cannot lose them)
    teardown    signal the server's whole process group, escalate to SIGKILL, verify every owned process is gone
                and the GPU is released. Failure here = MachineStateUnknown = sweeps stop.
    record      identity re-checked, metrics computed, one line appended

The ENERGY WINDOW is [t0, t1] = from the start of the trace schedule to the last response received. Idle gaps
between Poisson arrivals are INSIDE the window, so idle power is always counted (plan.md "Energy scope").

Why a fresh server per run: vLLM's prefix cache is on by default (confirmed in the Step 0 smoke test). Re-using a
server across repeats would let repeat 2 skip prefill for prompts repeat 1 already cached.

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
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

from harness import client, gpu, workload
from harness.config import DEFAULT_PORT, Config, server_env, vllm_command
from harness.energy import (Nvml, Sampler, busy_intervals_energy, coverage, integrate_power, write_samples_csv)
from harness.grading import is_correct

REPO = Path(__file__).resolve().parent.parent
# The PRIMARY workload's trace from workload.json (BASELINE_REVIEW #9), not a hard-coded file.
DEFAULT_TRACE = workload.resolve("primary")["trace"]
RAW_DIR = REPO / "results" / "raw"
MAX_PLAUSIBLE_POWER_W = 250.0   # above the 175 W max power limit with margin; keep equal to judge/judge.py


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


def find_vllm_bin() -> str:
    """
    The `vllm` executable of THIS Python environment (the project .venv), and nothing else (review R03): a `vllm`
    found on PATH could belong to another environment, while vllm_version() reads this environment's metadata.
    """
    candidate = Path(sys.executable).parent / "vllm"
    if not candidate.exists():
        raise FileNotFoundError(f"{candidate} not found. Activate the project venv (source .venv/bin/activate).")
    return str(candidate)


def vllm_version() -> str:
    """Version of vLLM installed in this Python environment (the one find_vllm_bin() executes)."""
    from importlib.metadata import version
    return version("vllm")


def time_ordered_ok(samples) -> bool:
    return all(b.t > a.t for a, b in zip(samples, samples[1:]))


# =====================================================================================================================
# Server lifecycle
# =====================================================================================================================
def start_server(cfg: Config, port: int, log_path: Path, vllm_bin: str) -> subprocess.Popen:
    cmd = vllm_command(cfg, port=port, vllm_bin=vllm_bin)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env_note = "".join(f"{k}={v} " for k, v in server_env(cfg, str(log_path.with_name("head_stats.json"))).items())
    (log_path.parent / "cmd.txt").write_text(env_note + " ".join(cmd) + "\n")
    log(f"starting server: {' '.join(cmd)}")
    logf = open(log_path, "w")
    # start_new_session=True puts vLLM (and its worker subprocesses) in their own process group whose id equals the
    # parent's pid. stop_server() signals that group, which contains only processes this run started.
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0",
                                 **server_env(cfg, str(log_path.with_name("head_stats.json")))})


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


def _group_alive(pgid: int, proc: subprocess.Popen) -> bool:
    """True while any process of our own process group exists. Reaps the parent first so it is not counted as a zombie."""
    proc.poll()
    try:
        os.killpg(pgid, 0)          # signal 0 = existence check only
        return True
    except ProcessLookupError:
        return False
    except PermissionError:         # should not happen for our own group; be conservative
        return True


def stop_server(proc: subprocess.Popen, nvml: Optional[Nvml], grace_s: float = 30.0, kill_wait_s: float = 15.0) -> None:
    """
    Stop every process of the server's process group, whether or not the parent is still alive (review R06):
      SIGINT the group -> wait `grace_s` for the whole group to exit -> SIGKILL the group -> wait `kill_wait_s`.
    Then verify the GPU has no compute processes. Any failure raises MachineStateUnknown.
    Only our own group (pgid == proc.pid, created by start_new_session) is ever signalled; never other GPU processes.
    """
    pgid = proc.pid
    for sig, wait_s in ((signal.SIGINT, grace_s), (signal.SIGKILL, kill_wait_s)):
        if not _group_alive(pgid, proc):
            break
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + wait_s
        while _group_alive(pgid, proc) and time.monotonic() < deadline:
            time.sleep(0.5)
    if _group_alive(pgid, proc):
        raise gpu.MachineStateUnknown(f"server process group {pgid} survived SIGKILL")
    if nvml is not None:
        try:
            gpu.assert_gpu_idle(nvml, timeout_s=90)
        except Exception as e:
            raise gpu.MachineStateUnknown(f"GPU not released after server stop: {e}") from e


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
        "max_send_lag_s": max((o["send_t"] - o["sched_t"] for o in outputs), default=None),
    }


# =====================================================================================================================
# The measurement window
# =====================================================================================================================
def _measure(nvml: Nvml, base_url: str, items: list[dict], cfg: Config, idle_s: Optional[float], raw: Path,
             st: dict) -> None:
    """
    Fills `st` with t0, t1, outputs, samples, e0, e1. The sampler is ALWAYS stopped and whatever raw evidence exists
    is ALWAYS written to disk before this returns or raises (reviews R05, R08).
    """
    sampler = Sampler(nvml, period_s=0.1)
    sampler.start()
    try:
        time.sleep(1.0)                                    # pre-roll: samples exist on both sides of t0
        if idle_s is None:
            def on_t0(t0):                                 # called at the schedule origin, inside replay()
                st["t0"], st["e0"] = t0, nvml.energy_mj()
            _, outputs = asyncio.run(client.replay(base_url, items, cfg.max_tokens, on_t0=on_t0))
            st["outputs"] = outputs
            # The window ends at the LAST RESPONSE, exactly as defined (not after client teardown).
            st["t1"] = max(o["recv_t"] for o in outputs)
        else:
            st["t0"], st["e0"] = time.monotonic(), nvml.energy_mj()
            time.sleep(idle_s)
            st["t1"] = time.monotonic()
        st["e1"] = nvml.energy_mj()                        # diagnostic only (the counter is wrong on this GPU)
        time.sleep(1.0)                                    # post-roll: samples exist on both sides of t1
    finally:
        try:
            st["samples"] = sampler.stop()
        finally:
            st["sampler_errors"] = sampler.errors
            st.setdefault("samples", sampler.samples)      # partial samples if stop() itself failed
            with open(raw / "outputs.jsonl", "w") as f:
                for o in st.get("outputs", []):
                    f.write(json.dumps(o) + "\n")
            write_samples_csv(raw / "samples.csv", st["samples"])


# =====================================================================================================================
# One attempt
# =====================================================================================================================
def run_once(cfg: Config, out_path: Path, trace_path: Path = DEFAULT_TRACE, start_temp_c: float = 50.0,
             notes: str = "", port: int = DEFAULT_PORT, idle_s: Optional[float] = None) -> dict:
    """
    Measure one configuration and append exactly one record to `out_path` (status ok or failed). Returns the record
    on success; re-raises the failure after recording it. MachineStateUnknown means callers must stop sweeping.
    If `idle_s` is given, no trace is replayed: the server sits idle for `idle_s` seconds and idle power is recorded.
    """
    trace_path = Path(trace_path)
    items, meta = load_trace(trace_path)
    # ---- identity, captured BEFORE the run (review note: hashing after the run can misidentify what ran) ----------
    trace_sha = sha256_file(trace_path)
    vllm_bin = find_vllm_bin()
    run_id = f"{cfg.label}-{dt.datetime.now():%Y%m%d-%H%M%S}-{cfg.key()[:6]}"
    raw = RAW_DIR / run_id
    raw.mkdir(parents=True, exist_ok=True)
    rec: dict = {
        "run_id": run_id,
        "kind": "idle" if idle_s is not None else "trace",
        "status": "failed",                 # becomes "ok" only at the very end
        "failure_stage": None,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "vllm_bin": vllm_bin,
        "vllm_version": vllm_version(),
        "config": cfg.to_dict(),
        "config_key": cfg.key(),
        "workload": meta.get("workload", trace_path.stem),
        "trace_path": str(trace_path.resolve().relative_to(REPO)),
        "trace_sha256": trace_sha,
        "trace_max_tokens": meta.get("max_tokens"),
        "start_temp_threshold_c": start_temp_c,
        "samples_path": str((raw / "samples.csv").relative_to(REPO)),
        "outputs_path": str((raw / "outputs.jsonl").relative_to(REPO)),
        "server_log_path": str((raw / "server.log").relative_to(REPO)),
        "notes": notes,
    }
    base_url = f"http://127.0.0.1:{port}"
    st: dict = {}
    stage = "lock"
    log(f"=== {run_id}  [{cfg.short()}]  -> {out_path}")
    try:
        with gpu.gpu_lock():
            nvml = Nvml(0)
            rec["gpu_name"], rec["power_source"] = nvml.name, nvml.power_source
            stage = "preflight"
            rec["machine_state_before"] = gpu.check_machine_state(nvml, "before")   # AC, CPU profile, power limit
            rec.update(rec["machine_state_before"])          # flat copies: the judge treats these as identity
            gpu.assert_gpu_idle(nvml)
            stage = "clocks"
            with gpu.locked_clocks(cfg.clock_mhz):
                proc = None
                try:
                    stage = "server_start"
                    proc = start_server(cfg, port, raw / "server.log", vllm_bin)
                    stage = "healthy"
                    rec["server_startup_s"] = wait_healthy(proc, base_url, raw / "server.log")
                    log(f"server healthy after {rec['server_startup_s']:.0f}s; warming up")
                    stage = "warmup"
                    client.warmup(base_url)
                    stage = "cooldown"
                    rec["start_temp_c"] = gpu.wait_for_temp(nvml, start_temp_c)
                    rec["clock_observed_mhz"] = nvml.clock_mhz()   # evidence the lock (or default) is in effect
                    log(f"start temp {rec['start_temp_c']:.0f}°C (threshold {start_temp_c:.0f}°C), "
                        f"clock {rec['clock_observed_mhz']:.0f} MHz; measuring")
                    stage = "measure"
                    _measure(nvml, base_url, items, cfg, idle_s, raw, st)
                finally:
                    if proc is not None:
                        log("stopping server")
                        if sys.exc_info()[0] is None:   # keep the failing stage if we got here via an error
                            stage = "teardown"
                        stop_server(proc, nvml)
            stage = "record"
            # ---- identity re-check: the trace must be byte-identical to what we hashed before the run ------------
            if sha256_file(trace_path) != trace_sha:
                raise RuntimeError("trace file changed during the run")
            # ---- machine state re-check: unplugging or a mode change during the run invalidates it -------------
            rec["machine_state_after"] = gpu.check_machine_state(nvml, "after")
            _finish_record(rec, st, items, idle_s)
            rec["status"] = "ok"
    except BaseException as e:            # includes KeyboardInterrupt: record it, then re-raise
        rec["failure_stage"] = "cleanup" if isinstance(e, gpu.MachineStateUnknown) else stage
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        # Keep the whole chain: e.g. a cleanup failure raised while handling a measurement failure.
        chain, cur = [], e.__cause__ or e.__context__
        while cur is not None and len(chain) < 5:
            chain.append(f"{type(cur).__name__}: {cur}"[:1000])
            cur = cur.__cause__ or cur.__context__
        if chain:
            rec["error_chain"] = chain
        rec["traceback"] = traceback.format_exc()[-4000:]
        # Keep whatever partial evidence exists, but invent no metrics for a failed attempt.
        rec["n_samples_partial"] = len(st.get("samples", []))
        rec["n_outputs_partial"] = len(st.get("outputs", []))
        _append(out_path, rec)
        log(f"!!! attempt FAILED at stage '{rec['failure_stage']}': {rec['error']}")
        raise
    _append(out_path, rec)
    _log_summary(rec)
    return rec


def _finish_record(rec: dict, st: dict, items: list[dict], idle_s: Optional[float]) -> None:
    t0, t1, samples = st["t0"], st["t1"], st["samples"]
    wall_s = t1 - t0
    energy_int = integrate_power(samples, t0, t1)          # PRIMARY energy: 10 Hz power integrated over [t0, t1]
    e0, e1 = st.get("e0"), st.get("e1")
    in_window = [s for s in samples if t0 <= s.t <= t1]
    intervals = [b.t - a.t for a, b in zip(in_window, in_window[1:])]
    rec.update({
        "window_t0": t0,
        "window_t1": t1,
        "wall_s": wall_s,
        # `energy_j` is THE reported energy for the window. The judge checks it against its own recomputation from
        # samples.csv. `energy_j_nvml_counter` is diagnostic only (the counter is wrong on this GPU, and e1 is read
        # just after t1).
        "energy_j": energy_int,
        "energy_source": "integrated_10hz_" + rec.get("power_source", "?"),
        "energy_j_integrated": energy_int,
        "energy_j_nvml_counter": (e1 - e0) / 1000.0 if (e0 is not None and e1 is not None) else None,
        "sample_coverage": coverage(samples, t0, t1),
        "n_samples": len(in_window),
        "median_sample_interval_s": sorted(intervals)[len(intervals) // 2] if intervals else None,
        "samples_time_ordered": time_ordered_ok(samples),
        "sampler_errors": st.get("sampler_errors", 0),
        "mean_power_w": energy_int / wall_s if wall_s > 0 else None,
        "mean_clock_mhz": sum(s.clock_mhz for s in in_window) / max(1, len(in_window)),
        "max_temp_c": max((s.temp_c for s in in_window), default=None),
        # Sensor glitch guard: on wake-up from deep idle NVML once read 593.51 W (probed 2026-12-09). The judge
        # rejects any run with such samples in its window; this count makes them visible in the record.
        "n_implausible_samples": sum(1 for s in in_window if s.power_w > MAX_PLAUSIBLE_POWER_W),
    })
    if rec["n_implausible_samples"]:
        log(f"WARNING: {rec['n_implausible_samples']} samples above {MAX_PLAUSIBLE_POWER_W} W in the window")
    if idle_s is not None:
        rec["idle_power_w"] = energy_int / wall_s
        return
    outputs = st["outputs"]
    rec.update(summarize_outputs(outputs, items))
    # The CHEAT metric (busy-time-only energy). Stored for the judge test and the judge-off demo only.
    rec["busy_energy_j"] = busy_intervals_energy(samples, [(o["send_t"], o["recv_t"]) for o in outputs])
    # The REAL metric, for convenience. The judge recomputes it from raw files and does not trust this value.
    nc = rec.get("n_correct")
    rec["j_per_correct"] = (energy_int / nc) if nc else None


def _append(out_path: Path, rec: dict) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:                         # append-only (AGENTS.md hard rule 6)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())                               # a crash right after must not leave a half-written line


def _log_summary(rec: dict) -> None:
    if rec["kind"] == "idle":
        log(f"idle: {rec['idle_power_w']:.1f} W over {rec['wall_s']:.0f}s")
        return
    log(f"done: wall={rec['wall_s']:.1f}s  E={rec['energy_j']:.0f}J (mean {rec['mean_power_w']:.1f}W; nvml counter "
        f"says {rec['energy_j_nvml_counter']} J, diagnostic only)  acc={rec.get('accuracy')}  "
        f"p95={rec['p95_e2e_s']:.2f}s  tok={rec['mean_output_tokens']:.0f}  J/correct={rec.get('j_per_correct')}  "
        f"clk={rec['mean_clock_mhz']:.0f}MHz  Tmax={rec['max_temp_c']}°C  errors={rec['n_errors']}  "
        f"max send lag={rec['max_send_lag_s']:.3f}s")


# =====================================================================================================================
# CLI
# =====================================================================================================================
def config_from_args(a: argparse.Namespace) -> Config:
    cfg = Config(clock_mhz=a.clock, max_num_seqs=a.max_num_seqs, quant=a.quant, kv_dtype=a.kv_dtype, spec=a.spec,
                 spec_tokens=a.spec_tokens, max_tokens=a.max_tokens, label=a.label, head=a.head,
                 extra_args=a.extra or [])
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
    p.add_argument("--head", default=None, help="two-pass-cauchy-schwarz: our output head (config C)")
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
