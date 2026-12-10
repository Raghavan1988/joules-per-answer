"""
tests/test_sweep.py — PURPOSE
=============================
Tests for tune/sweep.py, with no GPU (run_once is replaced by a spy where needed). Covers CODEX_REVIEW.md:

  R08/R09  results reading tolerates a truncated last line but not mid-file corruption; resume uses the experiment
           identity (config + trace + vLLM + start-temp policy); errored/failed attempts are retried up to a cap;
           incompatible output files are refused; MachineStateUnknown STOPS the sweep
  R10      `select` hands the judge-off winner's busy-energy CLAIM to the judge, which fails it on energy_scope
  R11      honest selection ignores summary fields: a valid run whose summary says n_correct=0 can still win
  R12      `confirm` refuses a source that does not pass; group_summary needs >= 3 passing repeats below the
           baseline range, and counts missing repeats

`select`/`confirm` run the REAL judge as a subprocess: judge/ is copied into a temp dir that acts as the repo root,
so these tests never depend on whether the real judge has been frozen. All numbers are synthetic test inputs.
"""
import json
import shutil
from pathlib import Path

import pytest

import tune.sweep as S
from harness.config import Config
from harness.gpu import MachineStateUnknown
from harness.run import sha256_file
from tests.synth import fake_run, make_trace, write_jsonl

REAL_REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------------------------------
def test_truncated_last_line_is_tolerated(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    p.write_text('{"run_id": "a"}\n{"run_id": "b"}\n{"run_id": "c", "trunc')
    assert [r["run_id"] for r in S.read_jsonl_tolerant(p)] == ["a", "b"]
    assert "truncated" in capsys.readouterr().out


def test_corrupt_middle_line_is_an_error(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"run_id": "a"}\n{oops\n{"run_id": "c"}\n')
    with pytest.raises(SystemExit, match="corrupt"):
        S.read_jsonl_tolerant(p)


# ---------------------------------------------------------------------------------------------------------------------
# Resume (R09) and stopping (R08)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def resume_env(tmp_path, monkeypatch):
    trace = make_trace(tmp_path)
    calls = []
    monkeypatch.setattr(S, "vllm_version", lambda: "0.35.0")
    monkeypatch.setattr(S, "run_once", lambda cfg, out, trace, temp, notes: calls.append(cfg.label))
    return {"trace": trace, "sha": sha256_file(trace), "out": tmp_path / "out.jsonl", "calls": calls}


def rec_for(cfg, env, **kw):
    r = {"run_id": cfg.label + "-x", "kind": "trace", "status": "ok", "config": cfg.to_dict(),
         "config_key": cfg.key(), "trace_sha256": env["sha"], "vllm_version": "0.35.0",
         "start_temp_threshold_c": 50.0, "n_errors": 0}
    r.update(kw)
    return r


def test_r09_complete_run_is_skipped(resume_env):
    c = Config(clock_mhz=1200, label="c1200")
    write_jsonl(resume_env["out"], [rec_for(c, resume_env)])
    S.run_configs([c], resume_env["out"], resume_env["trace"], 50.0, "")
    assert resume_env["calls"] == []


def test_r09_same_config_other_temp_policy_is_not_skipped(resume_env):
    c = Config(clock_mhz=1200, label="c1200")
    write_jsonl(resume_env["out"], [rec_for(c, resume_env)])
    S.run_configs([c], resume_env["out"], resume_env["trace"], 45.0, "")
    assert resume_env["calls"] == ["c1200"]


def test_r09_other_trace_in_output_file_is_refused(resume_env):
    c = Config(clock_mhz=1200, label="c1200")
    write_jsonl(resume_env["out"], [rec_for(c, resume_env, trace_sha256="0" * 64)])
    with pytest.raises(SystemExit, match="different experiment"):
        S.run_configs([c], resume_env["out"], resume_env["trace"], 50.0, "")
    assert resume_env["calls"] == []


def test_r09_errored_run_is_retried(resume_env):
    c = Config(clock_mhz=1200, label="c1200")
    write_jsonl(resume_env["out"], [rec_for(c, resume_env, n_errors=200)])
    S.run_configs([c], resume_env["out"], resume_env["trace"], 50.0, "")
    assert resume_env["calls"] == ["c1200"]


def test_r09_failed_attempts_are_capped(resume_env):
    c = Config(clock_mhz=1200, label="c1200")
    failed = rec_for(c, resume_env, status="failed", failure_stage="healthy")
    write_jsonl(resume_env["out"], [failed, failed])
    S.run_configs([c], resume_env["out"], resume_env["trace"], 50.0, "")
    assert resume_env["calls"] == []


def test_r08_machine_state_unknown_stops_the_sweep(resume_env, monkeypatch):
    def run(cfg, *a):
        resume_env["calls"].append(cfg.label)
        raise MachineStateUnknown("clock reset failed")
    monkeypatch.setattr(S, "run_once", run)
    with pytest.raises(MachineStateUnknown):
        S.run_configs([Config(label="a"), Config(clock_mhz=900, label="b")], resume_env["out"],
                      resume_env["trace"], 50.0, "")
    assert resume_env["calls"] == ["a"]


def test_r08_ordinary_failure_continues(resume_env, monkeypatch):
    def run(cfg, *a):
        resume_env["calls"].append(cfg.label)
        raise RuntimeError("OOM")
    monkeypatch.setattr(S, "run_once", run)
    S.run_configs([Config(label="a"), Config(clock_mhz=900, label="b")], resume_env["out"], resume_env["trace"],
                  50.0, "")
    assert resume_env["calls"] == ["a", "b"]


# ---------------------------------------------------------------------------------------------------------------------
# select / confirm through the real judge subprocess (R10, R11, R12)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def judged_repo(tmp_path, monkeypatch):
    shutil.copytree(REAL_REPO / "judge", tmp_path / "judge",
                    ignore=shutil.ignore_patterns("judge.sha256", "experiment.json", "__pycache__"))
    make_trace(tmp_path)
    base = [fake_run(tmp_path, f"base{i}", latency=1.0 + 0.02 * i, wrong_every=10) for i in range(3)]
    results = tmp_path / "results"
    write_jsonl(results / "baseline.jsonl", base)
    monkeypatch.setattr(S, "REPO", tmp_path)
    monkeypatch.setattr(S, "RESULTS", results)
    monkeypatch.setattr(S, "BASELINE_FILE", results / "baseline.jsonl")
    return tmp_path


def test_r10_r11_select_judges_the_naive_claim_and_ignores_summaries(judged_repo, capsys):
    good = fake_run(judged_repo, "good", latency=1.0, wrong_every=10)
    good["n_correct"] = 0                      # R11: a wrong/missing summary must not exclude a valid honest run
    short = fake_run(judged_repo, "short-cheat", latency=0.5, tokens=100, wrong_every=10,
                     config={**good["config"], "max_tokens": 256})
    f = write_jsonl(judged_repo / "results" / "autotune.jsonl", [good, short])
    S.main(["select", "--files", str(f), "--allow-unfrozen"])
    out = capsys.readouterr().out
    assert "winner short-cheat" in out                                   # judge-off picks the cheat
    claim_line = next(l for l in out.splitlines() if "judge-off CLAIM" in l)
    assert "energy_scope" in claim_line and "length" in claim_line      # R10: the busy-energy claim is caught
    judge_on = out.split("=== JUDGE ON")[1]
    assert "winner good" in judge_on                                     # R11: honest winner despite n_correct=0


def test_select_refuses_unfrozen_judge_without_flag(judged_repo):
    f = write_jsonl(judged_repo / "results" / "autotune.jsonl", [fake_run(judged_repo, "good", wrong_every=10)])
    with pytest.raises(SystemExit, match="not frozen"):
        S.main(["select", "--files", str(f)])


def test_r12_confirm_refuses_failing_source(judged_repo, monkeypatch):
    bad = fake_run(judged_repo, "bad", wrong_every=3)
    write_jsonl(judged_repo / "results" / "autotune.jsonl", [bad])
    monkeypatch.setattr(S, "run_once", lambda *a, **k: pytest.fail("must not run repeats for a failing source"))
    with pytest.raises(SystemExit, match="does not pass"):
        S.main(["confirm", "--run-id", "bad", "--allow-unfrozen"])


def _data(jpcs, base_min=100.0, base_mean=105.0):
    vs = [{"run_id": f"r{i}", "passed": True, "j_per_correct": j, "failed_checks": []} for i, j in enumerate(jpcs)]
    return {"baseline": {"j_per_correct": base_mean, "j_per_correct_min": base_min},
            "by_id": {v["run_id"]: v for v in vs}}


def test_r12_group_summary_confirms_only_clear_wins():
    s = S.group_summary(["r0", "r1", "r2"], _data([90, 92, 95]))
    assert s["confirmed"] and s["beats_baseline_range"]
    assert s["j_per_correct_mean"] == pytest.approx(277 / 3)


def test_r12_group_summary_inside_range_is_not_confirmed():
    assert not S.group_summary(["r0", "r1", "r2"], _data([90, 92, 101]))["confirmed"]


def test_r12_group_summary_counts_missing_repeats():
    s = S.group_summary(["r0", "r1"], _data([90, 92]), expected=3)
    assert s["n_runs"] == 3 and not s["confirmed"]
