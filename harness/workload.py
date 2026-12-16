"""
harness/workload.py — PURPOSE
=============================
One place that says which trace and which baseline file belong together (BASELINE_REVIEW #9).

Before this file, harness/run.py defaulted to trace/trace.jsonl and tune/sweep.py hard-coded results/baseline.jsonl,
so choosing the 1.5 req/s workload would NOT have redirected either of them. Now both read `workload.json` at the
repo root:

    "primary":   the workload claims are made on (trace + its baseline repeats)
    "secondary": a robustness check, judged against its OWN baseline, never mixed with the primary one

`check_trace_matches_baseline` refuses a run whose trace hash differs from the hash recorded in the baseline it will
be judged against, so a trace/baseline mix-up fails before any GPU time is spent rather than at judge time.

This module does NOT touch judge/ (hard rule 1). The judge gets the baseline file on its command line as before.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORKLOAD_FILE = REPO / "workload.json"
# Used only if workload.json is missing (e.g. an old checkout): the original 3 req/s pair.
FALLBACK = {"name": "r3", "trace": "trace/trace.jsonl", "baseline": "results/baseline.jsonl"}


def resolve(which: str = "primary", repo: Path = REPO) -> dict:
    """{'name', 'trace': Path, 'baseline': Path} for 'primary' or 'secondary' (paths made absolute under repo)."""
    workload_file = repo / WORKLOAD_FILE.name
    entry = json.loads(workload_file.read_text())[which] if workload_file.exists() else FALLBACK
    return {"name": entry["name"], "trace": repo / entry["trace"], "baseline": repo / entry["baseline"]}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_trace_matches_baseline(trace: Path, baseline: Path) -> None:
    """
    Raise ValueError if the baseline's successful trace runs were made on a different trace file than `trace`.
    A missing or empty baseline file is allowed (the baseline is being created).
    """
    baseline = Path(baseline)
    if not baseline.exists():
        return
    hashes = set()
    for line in baseline.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        is_ok_trace_run = record.get("status", "ok") == "ok" and record.get("kind", "trace") == "trace"
        if is_ok_trace_run and record.get("trace_sha256"):
            hashes.add(record["trace_sha256"])
    if not hashes:
        return
    got = _sha256(Path(trace))
    if hashes != {got}:
        raise ValueError(f"trace {trace} (sha256 {got[:12]}) does not match baseline {baseline} "
                         f"(trace hashes {sorted(h[:12] for h in hashes)}). Pass --experiment or a matching --trace.")
