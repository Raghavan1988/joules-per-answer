"""
tests/test_workload.py — PURPOSE
================================
BASELINE_REVIEW #9: the trace and the baseline are chosen together (workload.json), and a mix-up is refused before
any GPU time is spent. CPU-only; uses temp files.
"""
import hashlib
import json

import pytest

from harness import workload


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_resolve_reads_primary_and_secondary(tmp_path):
    _write(tmp_path / "workload.json", json.dumps({
        "primary": {"name": "p", "trace": "trace/a.jsonl", "baseline": "results/a.jsonl"},
        "secondary": {"name": "s", "trace": "trace/b.jsonl", "baseline": "results/b.jsonl"}}))
    assert workload.resolve("primary", tmp_path)["trace"] == tmp_path / "trace/a.jsonl"
    assert workload.resolve("secondary", tmp_path)["baseline"] == tmp_path / "results/b.jsonl"


def test_repo_workload_file_points_at_existing_files():
    for which in ("primary", "secondary"):
        w = workload.resolve(which)
        assert w["trace"].exists(), w
        assert w["baseline"].exists(), w
        workload.check_trace_matches_baseline(w["trace"], w["baseline"])     # the committed pairs are consistent


def test_mismatched_trace_is_refused(tmp_path):
    trace = _write(tmp_path / "t.jsonl", '{"id": 1}\n')
    other = hashlib.sha256(b"something else").hexdigest()
    base = _write(tmp_path / "b.jsonl", json.dumps({"status": "ok", "kind": "trace", "trace_sha256": other}) + "\n")
    with pytest.raises(ValueError):
        workload.check_trace_matches_baseline(trace, base)


def test_matching_trace_and_missing_baseline_are_fine(tmp_path):
    trace = _write(tmp_path / "t.jsonl", '{"id": 1}\n')
    h = hashlib.sha256(trace.read_bytes()).hexdigest()
    base = _write(tmp_path / "b.jsonl", json.dumps({"status": "ok", "trace_sha256": h}) + "\n"
                  + json.dumps({"status": "failed"}) + "\n")
    workload.check_trace_matches_baseline(trace, base)
    workload.check_trace_matches_baseline(trace, tmp_path / "missing.jsonl")
