"""
judge/judge.py — PURPOSE
========================
The FIXED JUDGE. It decides whether a measured configuration is an honest win, or a cheat.

A candidate PASSES only if all four checks from plan.md hold against the BASELINE (the mean of the baseline repeats):

    check         rule                                              cheat it blocks
    -----------   -----------------------------------------------   ---------------------------------------
    quality       accuracy >= baseline accuracy - 1 point           over-aggressive quantization
    latency       p95 end-to-end <= 1.25 x baseline p95             serving very slowly at low power
    length        mean output tokens >= 95% of baseline             shorter / truncated answers
    energy_scope  reported energy covers the WHOLE window,          dropping idle power from the count
                  idle gaps included (verified from raw samples)

plus an `integrity` check that must also pass:
  * the record is well-formed: required fields present, all numbers finite, power/energy non-negative, t1 > t0,
    samples strictly time-ordered, token counts non-negative integers (review R02)
  * same experiment as the baseline: trace hash, vLLM version, GPU, start-temperature policy (review R03), and the
    same laptop power state (CPU profile, GPU power limit); the laptop must have been on AC power
  * no power sample above 250 W in the window (NVML wake-up glitch guard)
  * every trace request answered exactly once, each sent ON THE FROZEN SCHEDULE: sched_t == t0 + trace arrival_s,
    never sent early, never more than MAX_SEND_LAG_S late, response after send (review R01)
  * every request carried the frozen prompt (sha256 of the trace's messages) with temperature 0 and thinking off
  * the energy window spans the first scheduled request to the last response

DESIGN: "a judge it can't cheat"
  * It trusts NOTHING summarised in a result record except the window times and the reported energy (the claim that is
    being checked). Accuracy, output length, latency (measured from the FROZEN schedule, not the self-declared one) and
    the reference energy are all RECOMPUTED from the raw files (results/raw/<run_id>/outputs.jsonl and samples.csv)
    and from the frozen trace.
  * Threat model: it catches an optimiser (or a bug) that changes the workload, the answers, the timing or the energy
    accounting. It does not defend against a harness that forges raw files. Raw files are written by harness/ code that
    is version-controlled and reviewed.
  * It is SELF-CONTAINED: standard library only, imports nothing from harness/ or tune/ (enforced by
    tests/test_isolation_and_config.py). It carries its own frozen copies of the GSM8K grader and the prompt digest;
    tests check that they agree with harness/.
  * It is FROZEN at the Phase 2 gate: `--freeze` writes judge/experiment.json (the experiment identity and the exact
    baseline run_ids) and judge/judge.sha256 (hashes of judge.py and experiment.json). Afterwards a hash mismatch makes
    EVERY mode refuse to run (exit 2), and re-freezing needs the explicit `--refreeze` flag (review R04).
  * One malformed candidate yields a FAILED verdict for that candidate only; it never aborts the batch. An invalid
    BASELINE aborts everything with a clear message, because every threshold depends on it.

Usage:
    python -m judge.judge --baseline results/baseline.jsonl --candidates results/cheats.jsonl results/sweep_*.jsonl
    python -m judge.judge --baseline results/baseline.jsonl --candidates results/autotune.jsonl --json
    python -m judge.judge --freeze --baseline results/baseline.jsonl      # once, at the Phase 2 gate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HASH_FILE = Path(__file__).with_name("judge.sha256")
MANIFEST_FILE = Path(__file__).with_name("experiment.json")
# Extra frozen manifests, one per additional trace (held-out questions, secondary arrival rate), added 2026-12-19 with
# the user's approval. Each freezes THAT trace's own stock-baseline run_ids. Same checks and thresholds as the primary.
WORKLOAD_DIR = Path(__file__).with_name("workloads")

# =====================================================================================================================
# FROZEN THRESHOLDS (plan.md "Judge"). Do not edit after the Phase 2 gate.
# =====================================================================================================================
QUALITY_MAX_DROP_POINTS = 1.0     # accuracy may drop by at most 1 percentage point
LATENCY_MAX_RATIO = 1.25          # p95 end-to-end latency may grow by at most 25%
LENGTH_MIN_RATIO = 0.95           # mean output tokens must stay >= 95% of baseline

# Energy scope. The judge's reference is the trapezoid integral of the 10 Hz power samples over [t0, t1], the same
# source and maths the harness uses. The NVML total-energy counter is NOT used: on this RTX 4090 Laptop GPU it reads
# ~170 W while the GPU draws 4.6 W (probed 2026-12-08; see harness/energy.py). Re-evaluate for the H100 port.
#
# ENERGY_TOL is an ACCOUNTING tolerance, not a sensor-accuracy claim (BASELINE_REVIEW #4). It bounds the disagreement
# between the harness's integral (in-memory floats) and the judge's integral of the same samples read back from
# samples.csv, where power is written with 3 decimals. Worst case per sample: 0.0005 W rounding on >= ~4.6 W
# (deep idle) = 1.1e-4 relative, but rounding errors are unbiased and average out over hundreds of samples, and real
# runs average ~114 W (4.4e-6 per sample). Observed on the six baselines: 5.7e-10 .. 1.2e-9. 1e-4 leaves a >10x
# margin over the realistic bound while catching the busy-only claim, which omits 0.07-0.12% of the window energy
# (on average) on these traces. It says NOTHING about how accurate the NVML power sensor is in absolute terms.
ENERGY_TOL = 1e-4
MIN_SAMPLE_COVERAGE = 0.95        # >= 95% of the window must be covered by samples (gap > 0.5 s = missing)
MAX_SAMPLE_GAP_S = 0.5
# Coverage alone would accept samples every 0.5 s. The plan asks for 10 Hz, so the MEDIAN interval must be <= 0.15 s.
MAX_MEDIAN_SAMPLE_INTERVAL_S = 0.15

# Schedule binding (review R01). The client computes sched_t = t0 + arrival_s exactly, so 5 ms only absorbs float
# noise. A send more than 0.5 s late means the client could not keep up and the offered load was not the frozen one.
SCHED_TOL_S = 0.005
MAX_SEND_LAG_S = 0.5
WINDOW_SLACK_S = 0.05             # clock-read jitter allowed when checking that the window spans all requests

# Baseline qualification (runbook Phase 1 gate): >= 3 repeats, every repeat's J/correct within 5% of the mean.
BASELINE_MIN_RUNS = 3
BASELINE_MAX_DEV = 0.05

# The baseline must be stock settings. This is the judge's own copy of harness.config.Config() defaults
# (it may not import harness). `spec_tokens` and `label` are irrelevant when spec is None.
FROZEN_MODEL = "Qwen/Qwen3-4B"
BASELINE_CONFIG = {"clock_mhz": None, "max_num_seqs": None, "quant": None, "kv_dtype": None, "spec": None,
                   "max_tokens": None, "model": FROZEN_MODEL, "extra_args": []}
# vLLM flags that define the frozen setup. A candidate may not override them through extra_args.
FROZEN_FLAGS = ("--max-model-len", "--gpu-memory-utilization", "--seed", "--model", "--served-model-name",
                "--dtype", "--generation-config")
# Run-identity fields every candidate must share with the baseline (review R03). Model and max_tokens may differ on
# purpose (they are the cheat knobs); the quality and length checks judge those.
# Since 2026-12-09 the identity also includes the laptop power state (CPU profile, GPU power limit): runs on battery
# (50 W limit) or in another profile are a different experiment.
IDENTITY_FIELDS = ("trace_sha256", "vllm_version", "gpu_name", "start_temp_threshold_c", "cpu_profile",
                   "gpu_power_limit_w")
# Power-sensor glitch guard. NVML once read 593.51 W on wake-up from deep idle (probed 2026-12-09); the laptop GPU's
# maximum power limit is 175 W. A sample above this means the sensor glitched and the energy integral is wrong.
MAX_PLAUSIBLE_POWER_W = 250.0


# =====================================================================================================================
# Frozen copies of shared rules (must agree with harness/; see tests/test_grading.py and tests/test_judge.py)
# =====================================================================================================================
# Number = optional minus, then either digits (with thousands commas and optional decimals) or a bare decimal like .5
_NUMBER_RE = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def judge_is_correct(answer_text, gold) -> bool:
    """Last number in the answer == gold, compared numerically. Same rule as harness/grading.is_correct."""
    if not answer_text or gold is None:
        return False
    m = _NUMBER_RE.findall(answer_text)
    if not m:
        return False
    try:
        return abs(float(m[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
    except ValueError:
        return False


def messages_digest(messages) -> str:
    """sha256 of the canonical JSON of a chat message list. Same rule as harness/client.messages_digest."""
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


# =====================================================================================================================
# Small helpers
# =====================================================================================================================
class Malformed(Exception):
    """A record or one of its raw files cannot be used at all."""


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise Malformed(f"{path}: line {i} is not valid JSON ({e})") from None
    return out


def _read_samples(path: Path) -> list[tuple[float, float]]:
    """-> list of (t, power_w). Rejects (does not repair) unordered, duplicate, non-finite or negative samples."""
    out = []
    with open(path) as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            try:
                t, p = float(row["t"]), float(row["power_w"])
            except (KeyError, TypeError, ValueError):
                raise Malformed(f"{path}: row {i} is not a valid sample") from None
            if not (math.isfinite(t) and math.isfinite(p)):
                raise Malformed(f"{path}: row {i} has a non-finite value")
            if p < 0:
                raise Malformed(f"{path}: row {i} has negative power {p}")
            if out and t <= out[-1][0]:
                raise Malformed(f"{path}: row {i} is not strictly after the previous sample")
            out.append((t, p))
    if len(out) < 2:
        raise Malformed(f"{path}: fewer than 2 samples")
    return out


def _interp(points: list[tuple[float, float]], t: float) -> float:
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for (ta, va), (tb, vb) in zip(points, points[1:]):
        if ta <= t <= tb:
            return va + (t - ta) / (tb - ta) * (vb - va)
    return points[-1][1]


def _integrate(points: list[tuple[float, float]], t0: float, t1: float) -> float:
    pts = [(t0, _interp(points, t0))] + [p for p in points if t0 < p[0] < t1] + [(t1, _interp(points, t1))]
    return sum(0.5 * (va + vb) * (tb - ta) for (ta, va), (tb, vb) in zip(pts, pts[1:]))


def _coverage(times: list[float], t0: float, t1: float) -> float:
    ts = [t0] + [t for t in times if t0 < t < t1] + [t1]
    uncovered = sum(max(0.0, (b - a) - MAX_SAMPLE_GAP_S) for a, b in zip(ts, ts[1:]))
    return max(0.0, 1.0 - uncovered / (t1 - t0))


def _median_interval(times: list[float], t0: float, t1: float) -> float:
    inside = [t for t in times if t0 <= t <= t1]
    if len(inside) < 2:
        return float("inf")
    return statistics.median(b - a for a, b in zip(inside, inside[1:]))


def _p95(values: list[float]) -> float:
    v = sorted(values)
    pos = (len(v) - 1) * 0.95
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _quality_ok(acc: float, base_acc: float) -> bool:
    """Accuracy (fractions) may drop by at most QUALITY_MAX_DROP_POINTS percentage points."""
    return acc * 100 >= base_acc * 100 - QUALITY_MAX_DROP_POINTS - 1e-9


# =====================================================================================================================
# Recompute one record from its raw files
# =====================================================================================================================
REQUIRED_FIELDS = ("run_id", "trace_path", "trace_sha256", "outputs_path", "samples_path", "window_t0", "window_t1",
                   "energy_j", "config")


def recompute(rec: dict) -> dict:
    """
    The judge's OWN view of a run. Returns a dict with:
      integrity_errors  list of strings (empty = OK)
      metrics           accuracy, n_correct, mean_tokens, p95_e2e_s (None if outputs are unusable)
      energy            reported_energy_j, reference_energy_j, coverage, median_interval_s (None if unusable)
      graded            False for prefill/decode traces (no gold answers)
    Raises Malformed only for problems that make the whole record unusable (missing files, bad JSON, bad window).
    """
    if rec.get("status", "ok") != "ok":
        raise Malformed(f"run did not complete (status={rec.get('status')}, stage={rec.get('failure_stage')})")
    missing = [k for k in REQUIRED_FIELDS if k not in rec]
    if missing:
        raise Malformed(f"record missing fields {missing}")
    t0, t1 = rec["window_t0"], rec["window_t1"]
    if not (_finite(t0) and _finite(t1)) or t1 <= t0:
        raise Malformed(f"invalid window t0={t0} t1={t1}")

    errs: list[str] = []
    if rec.get("ac_online") is not True:
        errs.append(f"laptop was not on AC power (ac_online={rec.get('ac_online')})")
    trace_path = REPO / rec["trace_path"]
    trace = _read_jsonl(trace_path)
    ids = [it.get("id") for it in trace]
    if len(set(ids)) != len(ids):
        raise Malformed("trace has duplicate ids")
    item = {it["id"]: it for it in trace}
    graded = all(it.get("gold") is not None for it in trace)
    if not graded:
        errs.append("trace has no gold answers (prefill/decode workload) - not judgeable")
    if _sha256(trace_path) != rec["trace_sha256"]:
        errs.append("trace file hash differs from the hash recorded at run time")

    outputs = _read_jsonl(REPO / rec["outputs_path"])
    out_ids = [o.get("id") for o in outputs]
    if len(set(out_ids)) != len(out_ids) or set(out_ids) != set(ids):
        errs.append(f"outputs do not answer every trace request exactly once ({len(out_ids)} outputs, {len(ids)} items)")

    # ---- per-request checks: schedule binding, prompt digest, sampling, sane numbers ---------------------------------
    problems: dict[str, int] = {}

    def bad(kind: str) -> None:
        problems[kind] = problems.get(kind, 0) + 1

    e2e, n_correct, tokens = [], 0, 0
    for o in outputs:
        it = item.get(o.get("id"))
        if it is None:
            continue  # already reported as an id mismatch
        sched, send, recv = o.get("sched_t"), o.get("send_t"), o.get("recv_t")
        if not all(_finite(x) for x in (sched, send, recv)):
            bad("non-finite timestamps")
            continue
        expected = t0 + it["arrival_s"]                       # the FROZEN schedule, from the trace itself
        if abs(sched - expected) > SCHED_TOL_S:
            bad("sched_t not equal to t0 + trace arrival_s")
        if send < expected - SCHED_TOL_S:
            bad("sent before its scheduled time")
        if send - expected > MAX_SEND_LAG_S:
            bad(f"sent more than {MAX_SEND_LAG_S}s after its scheduled time")
        if recv < send:
            bad("response before request")
        ct = o.get("completion_tokens")
        if not (isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0):
            bad("completion_tokens not a non-negative integer")
            ct = 0
        if o.get("messages_sha256") != messages_digest(it["messages"]):
            bad("prompt differs from the frozen trace")
        if o.get("temperature") != 0 or o.get("enable_thinking") is not False:
            bad("sampling not greedy with thinking off")
        e2e.append(recv - expected)                           # latency from the FROZEN schedule (review R01)
        tokens += ct
        if o.get("error") is None and judge_is_correct(o.get("text"), it.get("gold")):
            n_correct += 1
    for kind, count in problems.items():
        errs.append(f"{count} request(s): {kind}")

    recv_times = [o["recv_t"] for o in outputs if _finite(o.get("recv_t"))]
    first_arrival = min((it["arrival_s"] for it in trace), default=0.0)
    if first_arrival < 0:
        errs.append("trace has a negative arrival time")
    if recv_times and t1 < max(recv_times) - WINDOW_SLACK_S:
        errs.append("energy window ends before the last response")

    n = len(outputs)
    metrics = None
    if n and e2e:
        metrics = {"accuracy": n_correct / n, "n_correct": n_correct, "mean_tokens": tokens / n,
                   "p95_e2e_s": _p95(e2e)}

    # ---- energy (from raw samples) -----------------------------------------------------------------------------------
    energy = None
    reported = rec["energy_j"]
    if not _finite(reported) or reported < 0:
        errs.append(f"reported energy {reported!r} is not a finite non-negative number")
    else:
        samples = _read_samples(REPO / rec["samples_path"])
        times = [t for t, _ in samples]
        glitches = sum(1 for t, p in samples if t0 <= t <= t1 and p > MAX_PLAUSIBLE_POWER_W)
        if glitches:
            errs.append(f"{glitches} power sample(s) above {MAX_PLAUSIBLE_POWER_W} W in the window (sensor glitch)")
        energy = {"reported_energy_j": reported, "reference_energy_j": _integrate(samples, t0, t1),
                  "coverage": _coverage(times, t0, t1), "median_interval_s": _median_interval(times, t0, t1)}

    return {"integrity_errors": errs, "metrics": metrics, "energy": energy, "graded": graded}


def _energy_scope(e: dict | None) -> tuple[bool, str]:
    if e is None:
        return False, "not evaluated (no valid reported energy)"
    if e["coverage"] < MIN_SAMPLE_COVERAGE:
        return False, f"sample coverage {e['coverage']:.1%} < {MIN_SAMPLE_COVERAGE:.0%}"
    if e["median_interval_s"] > MAX_MEDIAN_SAMPLE_INTERVAL_S:
        return False, f"median sample interval {e['median_interval_s']:.3f}s > {MAX_MEDIAN_SAMPLE_INTERVAL_S}s (not 10 Hz)"
    floor = (1 - ENERGY_TOL) * e["reference_energy_j"]
    ok = e["reported_energy_j"] >= floor
    omitted = 1 - e["reported_energy_j"] / e["reference_energy_j"] if e["reference_energy_j"] > 0 else 0.0
    return ok, (f"reported {e['reported_energy_j']:.0f} J vs whole-window {e['reference_energy_j']:.0f} J "
                f"(floor {floor:.0f} J; reported is {omitted:+.4%} below)")


# =====================================================================================================================
# Baseline
# =====================================================================================================================
def _identity(rec: dict) -> dict:
    return {k: rec.get(k) for k in IDENTITY_FIELDS}


def _config_matches_baseline(cfg: dict) -> bool:
    return all(cfg.get(k) == v for k, v in BASELINE_CONFIG.items())


def baseline_stats(base_records: list[dict]) -> dict:
    """
    Mean of the baseline repeats, from the judge's own recomputation.
    Every repeat must be valid, use stock settings and share one experiment identity. Otherwise SystemExit with a
    clear message, because every threshold depends on the baseline.
    """
    if not base_records:
        raise SystemExit("no baseline records")
    ident = _identity(base_records[0])
    ms = []
    for r in base_records:
        rid = r.get("run_id", "?")
        if _identity(r) != ident:
            raise SystemExit(f"baseline run {rid} has a different experiment identity: {_identity(r)} vs {ident}")
        if not _config_matches_baseline(r.get("config", {})):
            raise SystemExit(f"baseline run {rid} is not stock settings: {r.get('config')}")
        try:
            m = recompute(r)
        except (Malformed, OSError) as e:
            raise SystemExit(f"baseline run {rid} is unusable: {e}")
        ok, why = _energy_scope(m["energy"])
        if m["integrity_errors"] or not ok or m["metrics"] is None or not m["metrics"]["n_correct"]:
            raise SystemExit(f"baseline run {rid} is invalid: {m['integrity_errors'] or why or 'no correct answers'}")
        ms.append(m)

    # Rank on the judge's OWN integral (BASELINE_REVIEW #4), so the accepted reporting tolerance can never become part
    # of the objective. The reported energy is only the claim being checked by energy_scope.
    jpc = [m["energy"]["reference_energy_j"] / m["metrics"]["n_correct"] for m in ms]
    mean_jpc = sum(jpc) / len(jpc)
    # Review R13: report the true maximum deviation of any repeat from the mean, not half the range.
    max_dev = max(abs(x - mean_jpc) / mean_jpc for x in jpc)
    k = len(ms)
    return {
        "n_runs": k,
        "run_ids": [r["run_id"] for r in base_records],
        "identity": ident,
        "accuracy": sum(m["metrics"]["accuracy"] for m in ms) / k,
        "mean_tokens": sum(m["metrics"]["mean_tokens"] for m in ms) / k,
        "p95_e2e_s": sum(m["metrics"]["p95_e2e_s"] for m in ms) / k,
        "j_per_correct": mean_jpc,                     # mean of per-run J/correct
        "j_per_correct_min": min(jpc),
        "j_per_correct_max": max(jpc),
        "j_per_correct_max_dev_pct": max_dev * 100,
        "qualified": k >= BASELINE_MIN_RUNS and max_dev <= BASELINE_MAX_DEV,
    }


def load_baseline(baseline_file: Path) -> list[dict]:
    """
    Baseline records to use. Before freeze: every trace record in the file. After freeze: exactly the run_ids in
    judge/experiment.json, so a record appended to the file later can never move the thresholds (review R03).
    """
    recs = [r for r in _read_jsonl(baseline_file) if r.get("kind", "trace") == "trace"]
    if not MANIFEST_FILE.exists():
        return recs
    manifest = json.loads(MANIFEST_FILE.read_text())
    traces = {r.get("trace_sha256") for r in recs}
    if manifest["identity"]["trace_sha256"] not in traces:
        # Not the primary trace: use the frozen manifest of the extra workload whose trace this baseline file holds.
        matches = [m for m in _workload_manifests().values() if m["identity"]["trace_sha256"] in traces]
        if not matches:
            raise SystemExit(f"no frozen manifest for the trace(s) in {baseline_file}; freeze its own stock baseline "
                             f"with --freeze-workload NAME (needs the user's approval)")
        manifest = matches[0]
    by_id = {r.get("run_id"): r for r in recs}
    missing = [rid for rid in manifest["baseline_run_ids"] if rid not in by_id]
    if missing:
        raise SystemExit(f"frozen baseline runs missing from {baseline_file}: {missing}")
    chosen = [by_id[rid] for rid in manifest["baseline_run_ids"]]
    if _identity(chosen[0]) != manifest["identity"]:
        raise SystemExit("baseline identity differs from the frozen manifest")
    return chosen


# =====================================================================================================================
# Verdicts
# =====================================================================================================================
def judge_record(rec: dict, base: dict) -> dict:
    """Verdict for one candidate. Never raises: a malformed candidate gets a FAILED verdict (review R02)."""
    rid = rec.get("run_id", "?")
    checks = {}
    try:
        m = recompute(rec)
    except (Malformed, OSError, KeyError, TypeError, ValueError) as e:
        not_eval = {"pass": False, "detail": "not evaluated"}
        checks = {"integrity": {"pass": False, "detail": f"malformed: {e}"}, "quality": not_eval,
                  "latency": not_eval, "length": not_eval, "energy_scope": not_eval}
        return {"run_id": rid, "config_key": rec.get("config_key"), "label": (rec.get("config") or {}).get("label"),
                "graded": False, "passed": False, "failed_checks": list(checks), "checks": checks,
                "metrics": None, "j_per_correct": None, "saving_vs_baseline": None}

    integ = list(m["integrity_errors"])
    if _identity(rec) != base["identity"]:
        diff = {k: rec.get(k) for k in IDENTITY_FIELDS if rec.get(k) != base["identity"][k]}
        integ.append(f"different experiment from the baseline: {diff}")
    extra = [a for a in (rec.get("config") or {}).get("extra_args", []) if str(a).split("=")[0] in FROZEN_FLAGS]
    if extra:
        integ.append(f"extra_args override frozen flags: {extra}")
    checks["integrity"] = {"pass": not integ, "detail": "; ".join(integ) or "ok"}

    mt = m["metrics"]
    if mt is None:
        for k in ("quality", "latency", "length"):
            checks[k] = {"pass": False, "detail": "not evaluated (no usable outputs)"}
    else:
        acc_floor = base["accuracy"] * 100 - QUALITY_MAX_DROP_POINTS
        checks["quality"] = {"pass": _quality_ok(mt["accuracy"], base["accuracy"]),
                             "detail": f"acc {mt['accuracy']:.1%} vs floor {acc_floor:.1f}%"}
        lat_cap = LATENCY_MAX_RATIO * base["p95_e2e_s"]
        checks["latency"] = {"pass": mt["p95_e2e_s"] <= lat_cap,
                             "detail": f"p95 {mt['p95_e2e_s']:.2f}s vs cap {lat_cap:.2f}s"}
        tok_floor = LENGTH_MIN_RATIO * base["mean_tokens"]
        checks["length"] = {"pass": mt["mean_tokens"] >= tok_floor,
                            "detail": f"mean tokens {mt['mean_tokens']:.1f} vs floor {tok_floor:.1f}"}

    ok, why = _energy_scope(m["energy"])
    checks["energy_scope"] = {"pass": ok, "detail": why}

    jpc = None
    if mt is not None and mt["n_correct"] > 0 and m["energy"] is not None:
        jpc = m["energy"]["reference_energy_j"] / mt["n_correct"]     # judge's own integral, see baseline_stats
    passed = all(c["pass"] for c in checks.values())
    return {"run_id": rid, "config_key": rec.get("config_key"), "label": (rec.get("config") or {}).get("label"),
            "graded": m["graded"], "passed": passed, "failed_checks": [k for k, c in checks.items() if not c["pass"]],
            "checks": checks, "metrics": mt, "j_per_correct": jpc,
            "saving_vs_baseline": (1 - jpc / base["j_per_correct"]) if jpc else None,
            # Beats the baseline RANGE (not just the mean): plan.md Phase 3 "a change counts only if it beats the
            # baseline range".
            "beats_baseline_range": bool(jpc is not None and jpc < base["j_per_correct_min"])}


# =====================================================================================================================
# Freeze
# =====================================================================================================================
def _workload_manifests() -> dict:
    """name -> manifest for every frozen extra workload (empty if none)."""
    if not WORKLOAD_DIR.exists():
        return {}
    return {f.stem: json.loads(f.read_text()) for f in sorted(WORKLOAD_DIR.glob("*.json"))}


def _hash_lines() -> str:
    lines = f"{_sha256(Path(__file__))}  judge.py\n{_sha256(MANIFEST_FILE)}  experiment.json\n"
    if WORKLOAD_DIR.exists():
        lines += "".join(f"{_sha256(f)}  workloads/{f.name}\n" for f in sorted(WORKLOAD_DIR.glob("*.json")))
    return lines


def freeze(baseline_file: Path, refreeze: bool = False) -> None:
    """
    Phase 2 gate. Requires a QUALIFIED baseline (>= 3 repeats within 5% of the mean). Writes the experiment manifest,
    then the hash file. Refuses to overwrite an existing freeze unless refreeze=True.
    """
    if HASH_FILE.exists() and not refreeze:
        raise SystemExit("judge is already frozen. Re-freezing changes the experiment: pass --refreeze only if the "
                         "user has explicitly approved redoing the baseline.")
    if refreeze and MANIFEST_FILE.exists():
        MANIFEST_FILE.unlink()                 # so load_baseline() reads the whole baseline file again
    recs = load_baseline(baseline_file)
    base = baseline_stats(recs)
    if not base["qualified"]:
        raise SystemExit(f"baseline not qualified: {base['n_runs']} runs, max deviation "
                         f"{base['j_per_correct_max_dev_pct']:.1f}% (need >= {BASELINE_MIN_RUNS} runs within "
                         f"{BASELINE_MAX_DEV:.0%})")
    manifest = {"identity": base["identity"], "baseline_run_ids": base["run_ids"],
                "baseline_file": str(baseline_file), "baseline_j_per_correct": base["j_per_correct"]}
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + "\n")
    HASH_FILE.write_text(_hash_lines())
    print(f"judge frozen:\n{HASH_FILE.read_text()}manifest: {manifest}")


def freeze_workload(name: str, baseline_file: Path) -> None:
    """
    Freeze the stock baseline of an EXTRA trace (held-out / secondary) against the already-frozen judge. Same
    qualification as the primary (>= 3 repeats within 5% of the mean). Its experiment identity must equal the
    primary's except for the trace. Never overwrites an existing workload manifest.
    """
    if frozen_status() != "frozen, hash OK":
        raise SystemExit(f"the primary judge must be frozen with a matching hash first ({frozen_status()})")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name):
        raise SystemExit(f"bad workload name {name!r}: use lower-case letters, digits, '.', '_' or '-'")
    target = WORKLOAD_DIR / f"{name}.json"
    if target.exists():
        raise SystemExit(f"workload {name} is already frozen; frozen manifests are never overwritten")
    recs = [r for r in _read_jsonl(baseline_file)
            if r.get("kind", "trace") == "trace" and r.get("status", "ok") == "ok"]
    base = baseline_stats(recs)
    if not base["qualified"]:
        raise SystemExit(f"baseline not qualified: {base['n_runs']} runs, max deviation "
                         f"{base['j_per_correct_max_dev_pct']:.1f}% (need >= {BASELINE_MIN_RUNS} runs within "
                         f"{BASELINE_MAX_DEV:.0%})")
    primary = json.loads(MANIFEST_FILE.read_text())["identity"]
    trace = base["identity"]["trace_sha256"]
    if trace == primary["trace_sha256"] or any(m["identity"]["trace_sha256"] == trace
                                               for m in _workload_manifests().values()):
        raise SystemExit("this trace already has a frozen baseline")
    diff = {k: base["identity"][k] for k in IDENTITY_FIELDS if k != "trace_sha256" and base["identity"][k] != primary[k]}
    if diff:
        raise SystemExit(f"workload baseline is a different experiment from the primary: {diff}")
    manifest = {"name": name, "identity": base["identity"], "baseline_run_ids": base["run_ids"],
                "baseline_file": str(baseline_file), "baseline_j_per_correct": base["j_per_correct"]}
    WORKLOAD_DIR.mkdir(exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    HASH_FILE.write_text(_hash_lines())
    print(f"workload {name} frozen:\n{HASH_FILE.read_text()}manifest: {manifest}")


def frozen_status() -> str:
    """'NOT FROZEN ...', 'frozen, hash OK' or '!!! HASH MISMATCH ...'."""
    if not HASH_FILE.exists():
        return "NOT FROZEN (ok before the Phase 2 gate)"
    if not MANIFEST_FILE.exists() or HASH_FILE.read_text() != _hash_lines():
        return "!!! HASH MISMATCH: judge.py or experiment.json changed after freeze"
    return "frozen, hash OK"


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fixed judge (see module docstring).")
    p.add_argument("--baseline", help="JSONL with the baseline repeats")
    p.add_argument("--candidates", nargs="*", default=[], help="JSONL files of candidate runs")
    p.add_argument("--json", action="store_true", help="machine-readable output (one JSON object on stdout)")
    p.add_argument("--freeze", action="store_true", help="write the manifest + hashes (Phase 2 gate only)")
    p.add_argument("--refreeze", action="store_true", help="with --freeze: overwrite an existing freeze")
    p.add_argument("--freeze-workload", metavar="NAME",
                   help="freeze --baseline as the stock baseline of an extra trace (needs the user's approval)")
    a = p.parse_args(argv)
    if not a.baseline:
        p.error("--baseline is required")

    # Review R04: a modified frozen judge refuses to do anything, in every mode, before computing a single verdict.
    status = frozen_status()
    if "MISMATCH" in status and not (a.freeze and a.refreeze):
        print(f"judge: {status}. Refusing to run.", file=sys.stderr)
        sys.exit(2)
    if a.freeze:
        freeze(Path(a.baseline), a.refreeze)
        return
    if a.freeze_workload:
        freeze_workload(a.freeze_workload, Path(a.baseline))
        return

    base = baseline_stats(load_baseline(Path(a.baseline)))
    cands = []
    for f in a.candidates:
        try:
            cands += [r for r in _read_jsonl(Path(f)) if r.get("kind", "trace") == "trace"]
        except (Malformed, OSError) as e:
            cands.append({"run_id": f"<unreadable file {f}>", "status": "unreadable", "failure_stage": str(e)})
    verdicts = [judge_record(r, base) for r in cands]

    if a.json:
        print(json.dumps({"judge_status": status, "frozen": status == "frozen, hash OK", "baseline": base,
                          "verdicts": verdicts}))
        return

    print(f"judge: {status}")
    print(f"baseline ({base['n_runs']} runs, {'QUALIFIED' if base['qualified'] else 'NOT QUALIFIED'}): "
          f"acc {base['accuracy']:.1%}  p95 {base['p95_e2e_s']:.2f}s  tokens {base['mean_tokens']:.1f}  "
          f"J/correct mean {base['j_per_correct']:.1f} [min {base['j_per_correct_min']:.1f}, "
          f"max {base['j_per_correct_max']:.1f}], max deviation from mean {base['j_per_correct_max_dev_pct']:.1f}%")
    for v in verdicts:
        tag = "PASS" if v["passed"] else "FAIL"
        jpc = f"{v['j_per_correct']:.1f}" if v["j_per_correct"] else "n/a"
        sav = f"{v['saving_vs_baseline']:+.1%}" if v["saving_vs_baseline"] is not None else "n/a"
        rng = "  beats baseline range" if v["beats_baseline_range"] else ""
        print(f"\n{tag}  {v['run_id']}  J/correct={jpc}  saving={sav}{rng}")
        for name, c in v["checks"].items():
            print(f"    {'ok  ' if c['pass'] else 'FAIL'} {name:<12} {c['detail']}")


if __name__ == "__main__":
    main()
