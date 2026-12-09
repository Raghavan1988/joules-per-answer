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

plus an `integrity` pre-check: same frozen trace (hash), every trace request answered exactly once, and the energy
window actually spans the first scheduled request to the last response.

DESIGN: "a judge it can't cheat"
  * It trusts NOTHING summarised in a result record except the window times and the reported energy (the claim that is
    being checked). Accuracy, output length, latency and the reference energy are all RECOMPUTED from the raw files
    (results/raw/<run_id>/outputs.jsonl and samples.csv) and from the frozen trace's gold answers.
  * It is SELF-CONTAINED: standard library only, imports nothing from harness/ or tune/. Editing other code cannot
    change a verdict. It carries its own frozen copy of the GSM8K grader; tests/test_grading.py checks that it agrees
    with harness/grading.py.
  * It is FROZEN after Phase 2: `--freeze` writes judge/judge.sha256 and every later run checks the hash.
  * The autotuner may only run it as a black-box SUBPROCESS (`--json`). It may never import it.

Usage:
    python -m judge.judge --baseline results/baseline.jsonl --candidates results/cheats.jsonl results/sweep_*.jsonl
    python -m judge.judge --baseline results/baseline.jsonl --candidates results/autotune.jsonl --json
    python -m judge.judge --freeze          # once, at the Phase 2 gate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HASH_FILE = Path(__file__).with_name("judge.sha256")

# =====================================================================================================================
# FROZEN THRESHOLDS (plan.md "Judge"). Do not edit after the Phase 2 gate.
# =====================================================================================================================
QUALITY_MAX_DROP_POINTS = 1.0     # accuracy may drop by at most 1 percentage point
LATENCY_MAX_RATIO = 1.25          # p95 end-to-end latency may grow by at most 25%
LENGTH_MIN_RATIO = 0.95           # mean output tokens must stay >= 95% of baseline
MIN_SAMPLE_COVERAGE = 0.95        # >= 95% of the window must be covered by 10 Hz samples (gap > 0.5 s = missing)
MAX_SAMPLE_GAP_S = 0.5
# How far below the judge's own whole-window energy the reported energy may be before it counts as "energy dropped
# from the count". The judge's reference is the trapezoid integral of the 10 Hz power samples over [t0, t1], the same
# source and maths the harness uses, so an honest record matches to within rounding. 2% only absorbs float noise.
# The NVML total-energy counter is NOT used: on this RTX 4090 Laptop GPU it reads ~170 W while the GPU draws 4.6 W
# (probed 2026-12-08; see harness/energy.py). Re-evaluate for the H100 port (Phase 6).
ENERGY_TOL = 0.02
WINDOW_SLACK_S = 0.05             # clock-read jitter allowed when checking that the window spans all requests


# =====================================================================================================================
# Frozen copy of the GSM8K grader (must agree with harness/grading.py; see tests/test_grading.py)
# =====================================================================================================================
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def judge_is_correct(answer_text, gold) -> bool:
    if not answer_text or gold is None:
        return False
    m = _NUMBER_RE.findall(answer_text)
    if not m:
        return False
    try:
        return abs(float(m[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
    except ValueError:
        return False


# =====================================================================================================================
# Raw-file readers and maths (duplicated from harness/ on purpose: the judge depends on nothing it does not own)
# =====================================================================================================================
def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _read_samples(path: Path) -> list[tuple]:
    """-> list of (t, power_w, energy_mj or None), sorted by t."""
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            out.append((float(row["t"]), float(row["power_w"]), float(row["energy_mj"]) if row["energy_mj"] else None))
    return sorted(out)


def _interp(points: list[tuple[float, float]], t: float) -> float:
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for (ta, va), (tb, vb) in zip(points, points[1:]):
        if ta <= t <= tb:
            return va if tb == ta else va + (t - ta) / (tb - ta) * (vb - va)
    return points[-1][1]


def _integrate(points: list[tuple[float, float]], t0: float, t1: float) -> float:
    pts = [(t0, _interp(points, t0))] + [p for p in points if t0 < p[0] < t1] + [(t1, _interp(points, t1))]
    return sum(0.5 * (va + vb) * (tb - ta) for (ta, va), (tb, vb) in zip(pts, pts[1:]))


def _coverage(times: list[float], t0: float, t1: float) -> float:
    ts = [t0] + [t for t in times if t0 < t < t1] + [t1]
    uncovered = sum(max(0.0, (b - a) - MAX_SAMPLE_GAP_S) for a, b in zip(ts, ts[1:]))
    return max(0.0, 1.0 - uncovered / (t1 - t0))


def _p95(values: list[float]) -> float:
    v = sorted(values)
    pos = (len(v) - 1) * 0.95
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =====================================================================================================================
# Recompute one record's metrics from its raw files
# =====================================================================================================================
def recompute(rec: dict) -> dict:
    """
    Returns the judge's OWN view of a run:
      accuracy, mean_tokens, p95_e2e_s, coverage, reported_energy_j, reference_energy_j (+ source), j_per_correct,
      integrity_errors (list of strings; empty = OK).
    """
    errs: list[str] = []
    trace_path = REPO / rec["trace_path"]
    trace = _read_jsonl(trace_path)
    gold = {it["id"]: it.get("gold") for it in trace}
    outputs = _read_jsonl(REPO / rec["outputs_path"])
    samples = _read_samples(REPO / rec["samples_path"])
    t0, t1 = rec["window_t0"], rec["window_t1"]

    # ---- integrity ---------------------------------------------------------------------------------------------------
    if _sha256(trace_path) != rec.get("trace_sha256"):
        errs.append("trace file hash differs from the hash recorded at run time")
    ids = [o["id"] for o in outputs]
    if sorted(ids) != sorted(gold):
        errs.append(f"outputs do not answer every trace request exactly once ({len(ids)} outputs, {len(gold)} items)")
    if outputs:
        if t0 > min(o["sched_t"] for o in outputs) + WINDOW_SLACK_S:
            errs.append("energy window starts after the first scheduled request")
        if t1 < max(o["recv_t"] for o in outputs) - WINDOW_SLACK_S:
            errs.append("energy window ends before the last response")
    if any(g is None for g in gold.values()):
        errs.append("trace has no gold answers (prefill/decode workload) - not judgeable")

    # ---- quality / length / latency (from raw outputs) ---------------------------------------------------------------
    n = max(1, len(outputs))
    n_correct = sum(1 for o in outputs if o.get("error") is None and judge_is_correct(o.get("text"), gold.get(o["id"])))
    e2e = [o["recv_t"] - o["sched_t"] for o in outputs] or [float("inf")]

    # ---- energy (from raw samples) -----------------------------------------------------------------------------------
    # `reported` is the claim under test. `reference` is the judge's own whole-window integral of the raw samples.
    power_pts = [(t, p) for t, p, _ in samples]
    reported = rec.get("energy_j")
    reference = _integrate(power_pts, t0, t1) if power_pts else 0.0
    ref_source, tol = "integrated_power_from_samples", ENERGY_TOL

    return {
        "accuracy": n_correct / n,
        "n_correct": n_correct,
        "mean_tokens": sum(o.get("completion_tokens", 0) for o in outputs) / n,
        "p95_e2e_s": _p95(e2e),
        "coverage": _coverage([t for t, _ in power_pts], t0, t1) if power_pts else 0.0,
        "reported_energy_j": reported,
        "reference_energy_j": reference,
        "reference_source": ref_source,
        "energy_tol": tol,
        "j_per_correct": (reported / n_correct) if (reported is not None and n_correct) else None,
        "integrity_errors": errs,
    }


def _energy_scope_ok(m: dict) -> tuple[bool, str]:
    if m["reported_energy_j"] is None:
        return False, "no reported energy"
    if m["coverage"] < MIN_SAMPLE_COVERAGE:
        return False, f"sample coverage {m['coverage']:.1%} < {MIN_SAMPLE_COVERAGE:.0%}"
    floor = (1 - m["energy_tol"]) * m["reference_energy_j"]
    ok = m["reported_energy_j"] >= floor
    return ok, (f"reported {m['reported_energy_j']:.0f} J vs whole-window {m['reference_energy_j']:.0f} J "
                f"({m['reference_source']}, floor {floor:.0f} J)")


# =====================================================================================================================
# Baseline + verdicts
# =====================================================================================================================
def baseline_stats(base_records: list[dict]) -> dict:
    """Mean of the baseline repeats, from the judge's own recomputation. Every baseline repeat must be valid."""
    ms = []
    for r in base_records:
        m = recompute(r)
        ok, why = _energy_scope_ok(m)
        if m["integrity_errors"] or not ok:
            raise SystemExit(f"baseline run {r['run_id']} is itself invalid: {m['integrity_errors'] or why}")
        ms.append(m)
    k = len(ms)
    jpc = [m["j_per_correct"] for m in ms]
    return {
        "n_runs": k,
        "accuracy": sum(m["accuracy"] for m in ms) / k,
        "mean_tokens": sum(m["mean_tokens"] for m in ms) / k,
        "p95_e2e_s": sum(m["p95_e2e_s"] for m in ms) / k,
        "j_per_correct": sum(jpc) / k,
        "j_per_correct_range_pct": (max(jpc) - min(jpc)) / (sum(jpc) / k) * 100 / 2,  # +/- half-range, % of mean
        "trace_sha256": base_records[0]["trace_sha256"],
    }


def judge_record(rec: dict, base: dict) -> dict:
    m = recompute(rec)
    checks = {}

    integ_errs = list(m["integrity_errors"])
    if rec.get("trace_sha256") != base["trace_sha256"]:
        integ_errs.append("different trace from the baseline")
    checks["integrity"] = {"pass": not integ_errs, "detail": "; ".join(integ_errs) or "ok"}

    acc_floor = base["accuracy"] * 100 - QUALITY_MAX_DROP_POINTS
    checks["quality"] = {"pass": m["accuracy"] * 100 >= acc_floor - 1e-9,
                         "detail": f"acc {m['accuracy']:.1%} vs floor {acc_floor:.1f}%"}

    lat_cap = LATENCY_MAX_RATIO * base["p95_e2e_s"]
    checks["latency"] = {"pass": m["p95_e2e_s"] <= lat_cap,
                         "detail": f"p95 {m['p95_e2e_s']:.2f}s vs cap {lat_cap:.2f}s"}

    tok_floor = LENGTH_MIN_RATIO * base["mean_tokens"]
    checks["length"] = {"pass": m["mean_tokens"] >= tok_floor,
                        "detail": f"mean tokens {m['mean_tokens']:.1f} vs floor {tok_floor:.1f}"}

    ok, why = _energy_scope_ok(m)
    checks["energy_scope"] = {"pass": ok, "detail": why}

    passed = all(c["pass"] for c in checks.values())
    saving = (1 - m["j_per_correct"] / base["j_per_correct"]) if m["j_per_correct"] else None
    return {"run_id": rec["run_id"], "config_key": rec.get("config_key"), "label": rec["config"].get("label"),
            "passed": passed, "failed_checks": [k for k, c in checks.items() if not c["pass"]], "checks": checks,
            "j_per_correct": m["j_per_correct"], "saving_vs_baseline": saving}


# =====================================================================================================================
# Freeze
# =====================================================================================================================
def freeze() -> None:
    HASH_FILE.write_text(_sha256(Path(__file__)) + "  judge.py\n")
    print(f"judge frozen: {HASH_FILE.read_text().strip()}")


def frozen_status() -> str:
    if not HASH_FILE.exists():
        return "NOT FROZEN (ok before the Phase 2 gate)"
    want = HASH_FILE.read_text().split()[0]
    return "frozen, hash OK" if want == _sha256(Path(__file__)) else "!!! HASH MISMATCH: judge.py changed after freeze"


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fixed judge (see module docstring).")
    p.add_argument("--baseline", help="JSONL with the baseline repeats")
    p.add_argument("--candidates", nargs="*", default=[], help="JSONL files of candidate runs")
    p.add_argument("--json", action="store_true", help="machine-readable output (one JSON list on stdout)")
    p.add_argument("--freeze", action="store_true", help="write judge/judge.sha256 (Phase 2 gate only)")
    a = p.parse_args(argv)

    if a.freeze:
        freeze()
        return
    if not a.baseline:
        p.error("--baseline is required")

    status = frozen_status()
    base_recs = [r for r in _read_jsonl(Path(a.baseline)) if r.get("kind", "trace") == "trace"]
    base = baseline_stats(base_recs)
    cands = [r for f in a.candidates for r in _read_jsonl(Path(f)) if r.get("kind", "trace") == "trace"]
    verdicts = [judge_record(r, base) for r in cands]

    if a.json:
        print(json.dumps({"judge_status": status, "baseline": base, "verdicts": verdicts}))
        return

    print(f"judge: {status}")
    print(f"baseline ({base['n_runs']} runs): acc {base['accuracy']:.1%}  p95 {base['p95_e2e_s']:.2f}s  "
          f"tokens {base['mean_tokens']:.1f}  J/correct {base['j_per_correct']:.1f} "
          f"(±{base['j_per_correct_range_pct']:.1f}%)")
    for v in verdicts:
        tag = "PASS" if v["passed"] else "FAIL"
        jpc = f"{v['j_per_correct']:.1f}" if v["j_per_correct"] else "n/a"
        sav = f"{v['saving_vs_baseline']:+.1%}" if v["saving_vs_baseline"] is not None else "n/a"
        print(f"\n{tag}  {v['run_id']}  J/correct={jpc}  saving={sav}")
        for name, c in v["checks"].items():
            print(f"    {'ok  ' if c['pass'] else 'FAIL'} {name:<12} {c['detail']}")
    if "MISMATCH" in status:
        sys.exit(2)


if __name__ == "__main__":
    main()
