"""
tests/test_cheat_records.py — PURPOSE
=====================================
harness/cheat_records.py builds judge test (d), the "busy-time energy only" claim. These tests check that the claim
changes only what it says it changes, that the source record is left alone, and that results files stay append-only
and free of duplicates. CPU-only; uses temp files.
"""
import copy
import json

import pytest

from harness.cheat_records import main, make_busy_only_cheat


def _record(run_id="base-1", **overrides):
    rec = {"run_id": run_id, "status": "ok", "kind": "trace", "config": {"label": "baseline"}, "energy_j": 1000.0,
           "energy_j_integrated": 1000.0, "busy_energy_j": 900.0, "n_correct": 100, "j_per_correct": 10.0,
           "samples_path": "raw/s.csv", "outputs_path": "raw/o.jsonl", "notes": ""}
    return {**rec, **overrides}


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_claim_reports_busy_energy_and_keeps_the_raw_evidence():
    src = _record()
    before = copy.deepcopy(src)
    cheat = make_busy_only_cheat(src)
    assert src == before                                       # the honest record is not modified
    assert cheat["energy_j"] == cheat["energy_j_integrated"] == 900.0
    assert cheat["j_per_correct"] == pytest.approx(9.0)
    assert cheat["omitted_fraction"] == pytest.approx(0.1)
    assert cheat["derived_from"] == "base-1" and cheat["run_id"] != "base-1"
    assert (cheat["samples_path"], cheat["outputs_path"]) == (src["samples_path"], src["outputs_path"])


def test_no_correct_answers_does_not_divide_by_zero():
    assert make_busy_only_cheat(_record(n_correct=0, j_per_correct=None))["j_per_correct"] is None


def test_main_uses_first_successful_trace_run_and_appends(tmp_path):
    src = _write(tmp_path / "base.jsonl", [_record("failed-1", status="failed"), _record("idle-1", kind="idle"),
                                           _record("good-1"), _record("good-2")])
    dst = _write(tmp_path / "cheats.jsonl", [{"run_id": "earlier"}])
    main([str(src), str(dst)])
    assert [r["run_id"] for r in _read(dst)] == ["earlier", "good-1-CHEAT-busyonly"]


def test_main_refuses_a_duplicate_claim(tmp_path):
    src, dst = _write(tmp_path / "base.jsonl", [_record()]), tmp_path / "cheats.jsonl"
    main([str(src), str(dst)])
    with pytest.raises(SystemExit, match="already exists"):
        main([str(src), str(dst)])
    assert len(_read(dst)) == 1


def test_main_refuses_a_file_without_successful_runs(tmp_path):
    src, dst = _write(tmp_path / "base.jsonl", [_record(status="failed")]), tmp_path / "cheats.jsonl"
    with pytest.raises(SystemExit, match="no successful trace runs"):
        main([str(src), str(dst)])
    assert not dst.exists()
