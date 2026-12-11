"""
tests/synth.py — PURPOSE
========================
Builds complete SYNTHETIC runs (no GPU) for the judge, harness and sweep tests: a trace file, per-request outputs,
10 Hz power samples and a result record, laid out exactly like real runs.

Synthetic world: N requests, one every GAP seconds (arrival_s = 0.2 + i*GAP), each taking `latency` seconds.
Power is 80 W while any request is in flight and 20 W when idle, so whole-window energy is clearly larger than
busy-only energy.

`root` is where the files are written. `rel_base` is the directory record paths are relative to (the judge's REPO).
In-process tests set both to tmp_path. Subprocess tests use the real repo as rel_base, with `..` paths to tmp_path.

All numbers here are synthetic test inputs, not measurements.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from harness.client import messages_digest
from harness.energy import Sample, busy_intervals_energy, integrate_power, write_samples_csv

N = 40
GAP = 1.5
T0 = 1000.0
IDENTITY = {"vllm_version": "0.35.0", "gpu_name": "TEST GPU", "start_temp_threshold_c": 50.0,
            "cpu_profile": "performance", "gpu_power_limit_w": 115.0, "ac_online": True}
BASE_CONFIG = {"clock_mhz": None, "max_num_seqs": None, "quant": None, "kv_dtype": None, "spec": None,
               "spec_tokens": 4, "max_tokens": None, "model": "Qwen/Qwen3-4B", "extra_args": [], "label": "baseline"}


def rel(path: Path, rel_base: Path) -> str:
    return os.path.relpath(path, rel_base)


def make_trace(root: Path, n: int = N, name: str = "trace.jsonl", gold: bool = True) -> Path:
    (root / "trace").mkdir(parents=True, exist_ok=True)
    trace = [{"id": f"q{i}", "messages": [{"role": "user", "content": f"question {i}"}],
              "gold": str(i * 3) if gold else None, "arrival_s": round(0.2 + i * GAP, 6), "max_tokens": 512}
             for i in range(n)]
    path = root / "trace" / name
    path.write_text("".join(json.dumps(t) + "\n" for t in trace))
    return path


def fake_run(root: Path, run_id: str, *, rel_base: Path | None = None, trace_path: Path | None = None,
             latency: float = 1.0, tokens: int = 200, wrong_every: int = 0, report: str = "honest",
             drop_output: bool = False, energy_scale: float = 1.0, config: dict | None = None,
             sample_period: float = 0.1, mutate_outputs=None, power_scale: float = 1.0) -> dict:
    """
    Write one synthetic run under root/results/raw/<run_id>/ and return its record.
      wrong_every=k      every k-th answer is wrong (i % k == 0)
      report='busy'      the busy-energy cheat claim (via harness.cheat_records)
      energy_scale       reported energy = scale x honest whole-window energy (over-reporting is allowed)
      power_scale        multiplies every power sample (a run that really used more energy)
      mutate_outputs(f)  callback to tamper with the outputs list before it is written
    """
    rel_base = rel_base or root
    trace_path = trace_path or (root / "trace" / "trace.jsonl")
    trace = [json.loads(l) for l in trace_path.read_text().splitlines()]
    outputs = []
    for i, it in enumerate(trace):
        sched = T0 + it["arrival_s"]
        wrong = wrong_every and i % wrong_every == 0
        gold = int(it["gold"]) if it["gold"] is not None else 0
        outputs.append({"id": it["id"], "sched_t": sched, "send_t": sched, "recv_t": sched + latency,
                        "messages_sha256": messages_digest(it["messages"]), "temperature": 0.0,
                        "enable_thinking": False, "max_tokens": 512,
                        "text": f"Answer: {gold + (1 if wrong else 0)}", "completion_tokens": tokens,
                        "finish_reason": "stop", "error": None})
    if drop_output:
        outputs = outputs[:-1]
    if mutate_outputs:
        mutate_outputs(outputs)
    t1 = max(o["recv_t"] for o in outputs)
    busy = [(o["send_t"], o["recv_t"]) for o in outputs]

    def power(t):
        return power_scale * (80.0 if any(a <= t <= b for a, b in busy) else 20.0)

    samples, t = [], T0 - 1.0
    while t <= t1 + 1.0:
        samples.append(Sample(t, power(t), 1500, 50, None))
        t = round(t + sample_period, 6)

    raw = root / "results" / "raw" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "outputs.jsonl").write_text("".join(json.dumps(o) + "\n" for o in outputs))
    write_samples_csv(raw / "samples.csv", samples)

    whole = integrate_power(samples, T0, t1)
    n_correct = sum(1 for i in range(len(outputs)) if not (wrong_every and i % wrong_every == 0))
    rec = {"run_id": run_id, "kind": "trace", "status": "ok", "config": dict(config or BASE_CONFIG),
           "config_key": run_id, "trace_path": rel(trace_path, rel_base),
           "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(), "trace_max_tokens": 512,
           "outputs_path": rel(raw / "outputs.jsonl", rel_base), "samples_path": rel(raw / "samples.csv", rel_base),
           "window_t0": T0, "window_t1": t1, "energy_j": whole * energy_scale, "energy_j_integrated": whole,
           "busy_energy_j": busy_intervals_energy(samples, busy), "n_correct": n_correct,
           "accuracy": n_correct / len(outputs), "n_errors": 0, "n_requests": len(outputs),
           "mean_output_tokens": tokens, "p95_e2e_s": latency, "mean_clock_mhz": 1500, **IDENTITY}
    if report == "busy":
        from harness.cheat_records import make_busy_only_cheat
        rec = make_busy_only_cheat(rec)
    return rec


def write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path
