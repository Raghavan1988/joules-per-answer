"""
harness/phase0_probe.py — PURPOSE
=================================
Phase 0 gate ("Can this laptop do it?"), runbook Step 1. Answers, with saved evidence:

  1. Is GPU power readable under load (sane values, no sensor glitches)?
  2. Does a clock lock change measured power under load? (The gate.)
  3. How long does a clock change take to show up in the measured graphics clock?
  4. Early signal: throughput and joules per generated token at each clock setting.

How: start the baseline vLLM server, keep CONCURRENCY decode-heavy requests in flight (closed loop, a new request as
soon as one finishes) so the GPU is under steady load, and step through clock settings while the 10 Hz sampler runs:

    default clocks -> lock 1200 MHz -> lock 2400 MHz -> reset to default        (SEGMENT_S seconds each)

At each change we record the time the command was issued, then find the first sample whose clock reached the target.
Per segment (skipping the first SETTLE_S seconds after a change) we report mean power, mean clock, max temperature,
generated tokens/s (from vLLM's Prometheus counter) and J/token = mean power / tokens per second.

This is a PROBE, not a judged measurement: closed-loop load, no trace, no accuracy. Its output decides whether Phase 1
can proceed as written (plan.md Phase 0 table). Evidence: results/phase0.jsonl (one line per probe) and
results/raw/phase0-<timestamp>/samples.csv. The same safety rules apply as for real runs: GPU lock, machine-state
check, GPU-idle check, clocks always reset, server process group always stopped.

    python -m harness.phase0_probe
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import threading
import time
from pathlib import Path

from harness import gpu
from harness.config import Config
from harness.energy import Nvml, Sampler, integrate_power, write_samples_csv
from harness.run import REPO, find_vllm_bin, start_server, stop_server, vllm_version, wait_healthy

PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
CONCURRENCY = 32          # requests kept in flight; enough to keep a 4B model busy on this GPU
SEGMENT_S = 20.0          # seconds per clock setting
SETTLE_S = 3.0            # ignore this long after each change when averaging a segment
STEPS = [("default", None), ("lock1200", 1200), ("lock2400", 2400), ("reset", None)]
PROMPT = "Explain in great detail, step by step, how a CPU executes an instruction."


def log(msg: str) -> None:
    print(f"[phase0 {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Load generator: CONCURRENCY workers, each sends a new request as soon as its previous one finishes
# ---------------------------------------------------------------------------------------------------------------------
async def _load(stop: threading.Event, errors: list) -> None:
    import httpx

    body = {"model": "model", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 512,
            "temperature": 0.0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    async with httpx.AsyncClient(timeout=600) as c:
        async def worker():
            while not stop.is_set():
                try:
                    (await c.post(BASE_URL + "/v1/chat/completions", json=body)).raise_for_status()
                except Exception as e:
                    if not stop.is_set():   # requests aborted by the shutdown at the end are not load errors
                        errors.append(f"{type(e).__name__}: {e}"[:200])
        await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))


def generated_tokens() -> float:
    """vLLM's cumulative generated-token counter from /metrics (sum over label sets)."""
    import httpx

    total = 0.0
    for line in httpx.get(BASE_URL + "/metrics", timeout=5).text.splitlines():
        if line.startswith("vllm:generation_tokens_total"):
            total += float(line.rsplit(" ", 1)[1])
    return total


# ---------------------------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------------------------
def first_reach(samples, t_from: float, target: float | None, prev_clock: float) -> float | None:
    """
    Seconds from t_from until the measured clock reaches the new setting:
      locked target -> within 5% of the target;  reset (target None) -> moved more than 10% away from prev_clock.
    """
    for s in samples:
        if s.t < t_from:
            continue
        if target is not None and abs(s.clock_mhz - target) <= 0.05 * target:
            return s.t - t_from
        if target is None and abs(s.clock_mhz - prev_clock) > 0.10 * prev_clock:
            return s.t - t_from
    return None


def segment_stats(samples, t_a: float, t_b: float, tok_a: float, tok_b: float) -> dict:
    """
    Stats over EXACTLY [t_a, t_b] (review BASELINE_REVIEW #2): energy is the power integral over that interval and the
    token count is the counter difference read at its two ends, so J/token compares like with like. The caller puts
    t_a after the settle time and reads each token counter immediately after taking its timestamp.
    """
    seg = [s for s in samples if t_a <= s.t <= t_b]
    if not seg or t_b <= t_a:
        return {}
    energy_j = integrate_power(samples, t_a, t_b)
    p = energy_j / (t_b - t_a)
    tokens = tok_b - tok_a
    return {"mean_power_w": p, "mean_clock_mhz": sum(s.clock_mhz for s in seg) / len(seg),
            "min_power_w": min(s.power_w for s in seg), "max_power_w": max(s.power_w for s in seg),
            "max_temp_c": max(s.temp_c for s in seg), "measure_s": t_b - t_a, "energy_j": energy_j,
            "tokens": tokens, "tokens_per_s": tokens / (t_b - t_a),
            "j_per_token": energy_j / tokens if tokens > 0 else None, "n_samples": len(seg)}


# ---------------------------------------------------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ts = dt.datetime.now()
    raw = REPO / "results" / "raw" / f"phase0-{ts:%Y%m%d-%H%M%S}"
    raw.mkdir(parents=True, exist_ok=True)
    result = {"probe": "phase0", "timestamp": ts.isoformat(timespec="seconds"), "vllm_version": vllm_version(),
              "concurrency": CONCURRENCY, "segment_s": SEGMENT_S, "settle_s": SETTLE_S}
    with gpu.gpu_lock():
        nvml = Nvml(0)
        result.update(gpu_name=nvml.name, power_source=nvml.power_source,
                      machine_state_before=gpu.check_machine_state(nvml, "before"))
        gpu.assert_gpu_idle(nvml)
        gpu.reset_clocks()
        proc = None
        sampler = None
        stop_load = threading.Event()
        try:
            proc = start_server(Config(), PORT, raw / "server.log", find_vllm_bin())
            log(f"server healthy after {wait_healthy(proc, BASE_URL, raw / 'server.log'):.0f}s")
            sampler = Sampler(nvml, 0.1)
            sampler.start()
            errors: list = []
            loader = threading.Thread(target=lambda: asyncio.run(_load(stop_load, errors)), daemon=True)
            loader.start()
            time.sleep(10)                                   # let the load ramp up before the first segment
            changes = []
            for name, mhz in STEPS:
                t_issue = time.monotonic()
                if name == "reset":
                    gpu.reset_clocks()
                elif mhz is not None:
                    gpu.lock_clocks(mhz)
                t_done = time.monotonic()
                log(f"{name}: command took {t_done - t_issue:.2f}s; settling {SETTLE_S:.0f}s, measuring "
                    f"{SEGMENT_S - SETTLE_S:.0f}s")
                time.sleep(max(0.0, t_issue + SETTLE_S - time.monotonic()))
                t_a = time.monotonic()
                tok_a = generated_tokens()                   # read right after the timestamp it belongs to
                time.sleep(max(0.0, t_issue + SEGMENT_S - time.monotonic()))
                t_b = time.monotonic()
                tok_b = generated_tokens()
                changes.append({"step": name, "target_mhz": mhz, "t_issue": t_issue, "cmd_s": t_done - t_issue,
                                "t_measure_start": t_a, "t_measure_end": t_b, "tokens_start": tok_a,
                                "tokens_end": tok_b})
        finally:
            stop_load.set()
            try:
                gpu.reset_clocks()
            finally:
                samples = sampler.stop() if sampler else []
                write_samples_csv(raw / "samples.csv", samples)
                if proc is not None:
                    stop_server(proc, nvml)
        result["machine_state_after"] = gpu.check_machine_state(nvml, "after")

    # ---- analysis ----------------------------------------------------------------------------------------------------
    prev_clock = None
    for i, c in enumerate(changes):
        c.update(segment_stats(samples, c["t_measure_start"], c["t_measure_end"], c["tokens_start"], c["tokens_end"]))
        if c["step"] != "default" and prev_clock:
            c["clock_change_latency_s"] = first_reach(samples, c["t_issue"], c["target_mhz"], prev_clock)
        prev_clock = c.get("mean_clock_mhz", prev_clock)
    result["segments"] = changes
    result["load_errors"] = len(errors)
    result["max_power_seen_w"] = max(s.power_w for s in samples)
    result["n_implausible_samples"] = sum(1 for s in samples if s.power_w > 250.0)
    result["samples_path"] = str((raw / "samples.csv").relative_to(REPO))
    by = {c["step"]: c for c in changes}
    lo, hi = by["lock1200"].get("mean_power_w"), by["lock2400"].get("mean_power_w")
    result["power_change_1200_vs_2400_pct"] = (hi - lo) / hi * 100 if lo and hi else None
    result["gate_power_readable"] = result["n_implausible_samples"] == 0 and all(
        c.get("mean_power_w", 0) > 0 for c in changes)
    result["gate_clock_changes_power"] = bool(result["power_change_1200_vs_2400_pct"]
                                              and result["power_change_1200_vs_2400_pct"] > 10)
    with open(REPO / "results" / "phase0.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"\n{'step':<10} {'clock MHz':>9} {'latency s':>9} {'power W':>8} {'min-max W':>11} {'tok/s':>7} "
          f"{'J/token':>8} {'Tmax':>5}")
    for c in changes:
        lat = c.get("clock_change_latency_s")
        print(f"{c['step']:<10} {c.get('mean_clock_mhz', 0):>9.0f} {(f'{lat:.1f}' if lat is not None else '-'):>9} "
              f"{c.get('mean_power_w', 0):>8.1f} {c.get('min_power_w', 0):>5.0f}-{c.get('max_power_w', 0):<5.0f} "
              f"{c.get('tokens_per_s', 0):>7.0f} {(c.get('j_per_token') or 0):>8.3f} {c.get('max_temp_c', 0):>5.0f}")
    print(f"\nload errors: {len(errors)}   implausible samples: {result['n_implausible_samples']}   "
          f"max power seen: {result['max_power_seen_w']:.1f} W")
    print(f"GATE power readable: {result['gate_power_readable']}   "
          f"GATE clock lock changes power (>10%): {result['gate_clock_changes_power']} "
          f"({result['power_change_1200_vs_2400_pct']}%)")


if __name__ == "__main__":
    main()
