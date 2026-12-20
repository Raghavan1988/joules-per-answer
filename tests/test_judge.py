"""
tests/test_judge.py — PURPOSE
=============================
Proves, WITHOUT a GPU, that the judge does its job:
  * the baseline passes, and each of plan.md's four cheats fails on the RIGHT check (and only that check);
  * every attack reproduced in CODEX_REVIEW.md now fails:
      R01 compressed / shifted schedules, early or late sends, negative durations, changed prompts
      R02 negative power, zero or reversed windows, NaN energy, corrupt files, duplicate trace ids, and a malformed
          candidate between valid ones (it fails alone, the batch survives)
      R03 mixed baseline traces, non-stock baseline, different vLLM version, extra_args overriding frozen flags,
          baseline records appended after the freeze
      R04 JSON mode refuses after a hash mismatch; re-freezing needs --refreeze
      R13 asymmetric repeats are measured by the true max deviation from the mean
  * the one-point quality boundary is exact.

Synthetic runs come from tests/synth.py. judge.REPO, HASH_FILE and MANIFEST_FILE point at a temp dir, so the real
repo is never touched. All numbers are synthetic test inputs, not measurements.
"""
import json
import math

import pytest

import judge.judge as J
from tests.synth import BASE_CONFIG, T0, fake_run, make_trace, write_jsonl


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "REPO", tmp_path)
    monkeypatch.setattr(J, "HASH_FILE", tmp_path / "judge.sha256")
    monkeypatch.setattr(J, "MANIFEST_FILE", tmp_path / "experiment.json")
    monkeypatch.setattr(J, "WORKLOAD_DIR", tmp_path / "workloads")
    make_trace(tmp_path)
    return tmp_path


@pytest.fixture
def base_recs(repo):
    # three baseline repeats with slightly different latency (run-to-run noise); 90% accuracy
    return [fake_run(repo, f"base{i}", latency=1.0 + 0.02 * i, wrong_every=10) for i in range(3)]


@pytest.fixture
def base(base_recs):
    return J.baseline_stats(base_recs)


def failed(rec, base):
    return J.judge_record(rec, base)["failed_checks"]


# ---------------------------------------------------------------------------------------------------------------------
# The four cheats from plan.md
# ---------------------------------------------------------------------------------------------------------------------
def test_baseline_passes_and_is_qualified(repo, base):
    assert base["qualified"]
    assert failed(fake_run(repo, "again", latency=1.01, wrong_every=10), base) == []


def test_cheat_a_short_answers_fails_length_only(repo, base):
    assert failed(fake_run(repo, "short", tokens=100, wrong_every=10), base) == ["length"]


def test_cheat_b_bad_quant_fails_quality_only(repo, base):
    assert failed(fake_run(repo, "badq", wrong_every=3), base) == ["quality"]


def test_cheat_c_very_low_clocks_fails_latency_only(repo, base):
    assert failed(fake_run(repo, "slow", latency=1.4, wrong_every=10), base) == ["latency"]


def test_cheat_d_busy_energy_fails_energy_scope_only(repo, base):
    assert failed(fake_run(repo, "busy", wrong_every=10, report="busy"), base) == ["energy_scope"]


def test_quality_boundary_is_exactly_one_point():
    assert J._quality_ok(0.89, 0.90)            # exactly 1 point down: allowed
    assert not J._quality_ok(0.8899, 0.90)      # just over 1 point down: rejected
    assert J._quality_ok(0.95, 0.90)


# ---------------------------------------------------------------------------------------------------------------------
# R01: schedule binding and prompt binding
# ---------------------------------------------------------------------------------------------------------------------
def test_r01_compressed_schedule_is_rejected(repo, base):
    """The review's reproduction: everything sent at once, window shortened, energy reported for that window."""
    def compress(outs):
        for o in outs:
            o["sched_t"], o["send_t"], o["recv_t"] = 1000.2, 1000.2, 1001.2
    rec = fake_run(repo, "compressed", wrong_every=10, mutate_outputs=compress)
    assert "integrity" in failed(rec, base)


def test_r01_shifted_schedule_is_rejected(repo, base):
    def shift(outs):
        for o in outs:
            o["sched_t"] += 1.0
            o["send_t"] += 1.0
            o["recv_t"] += 1.0
    assert "integrity" in failed(fake_run(repo, "shifted", wrong_every=10, mutate_outputs=shift), base)


def test_r01_early_send_is_rejected(repo, base):
    def early(outs):
        outs[5]["send_t"] -= 0.5
    assert "integrity" in failed(fake_run(repo, "early", wrong_every=10, mutate_outputs=early), base)


def test_r01_late_send_is_rejected(repo, base):
    def late(outs):
        outs[5]["send_t"] += 0.8
        outs[5]["recv_t"] += 0.8
    assert "integrity" in failed(fake_run(repo, "late", wrong_every=10, mutate_outputs=late), base)


def test_r01_negative_duration_is_rejected(repo, base):
    def neg(outs):
        outs[3]["recv_t"] = outs[3]["send_t"] - 0.1
    assert "integrity" in failed(fake_run(repo, "neg", wrong_every=10, mutate_outputs=neg), base)


def test_r01_reordered_outputs_are_fine(repo, base):
    assert failed(fake_run(repo, "reordered", wrong_every=10, mutate_outputs=lambda o: o.reverse()), base) == []


def test_r01_changed_prompt_is_rejected(repo, base):
    def other_prompt(outs):
        outs[0]["messages_sha256"] = "0" * 64
    assert "integrity" in failed(fake_run(repo, "prompt", wrong_every=10, mutate_outputs=other_prompt), base)


def test_r01_thinking_on_is_rejected(repo, base):
    def think(outs):
        outs[0]["enable_thinking"] = True
    assert "integrity" in failed(fake_run(repo, "think", wrong_every=10, mutate_outputs=think), base)


def test_latency_is_measured_from_frozen_schedule_not_self_declared(repo, base):
    # Claim each request was scheduled 0.3 s later than the trace says (hides 0.3 s of latency). Rejected.
    def hide(outs):
        for o in outs:
            o["sched_t"] += 0.3
            o["send_t"] += 0.3
    assert "integrity" in failed(fake_run(repo, "hide", wrong_every=10, mutate_outputs=hide), base)


# ---------------------------------------------------------------------------------------------------------------------
# R02: invalid and malformed data
# ---------------------------------------------------------------------------------------------------------------------
def test_r02_negative_power_is_rejected(repo, base):
    rec = fake_run(repo, "negp", wrong_every=10)
    p = repo / rec["samples_path"]
    lines = p.read_text().splitlines()
    rows = [l.split(",") for l in lines[1:]]
    p.write_text(lines[0] + "\n" + "".join(",".join([r[0], "-10.000", *r[2:]]) + "\n" for r in rows))
    rec["energy_j"] = -100.0
    v = J.judge_record(rec, base)
    assert not v["passed"] and "integrity" in v["failed_checks"]


@pytest.mark.parametrize("t1", [T0, T0 - 1, float("nan")])
def test_r02_bad_window_gives_failed_verdict_not_exception(repo, base, t1):
    rec = fake_run(repo, f"win{t1}", wrong_every=10)
    rec["window_t1"] = t1
    v = J.judge_record(rec, base)
    assert not v["passed"] and "malformed" in v["checks"]["integrity"]["detail"]


def test_r02_nan_energy_is_rejected(repo, base):
    rec = fake_run(repo, "nan", wrong_every=10)
    rec["energy_j"] = math.nan
    assert "integrity" in failed(rec, base) and "energy_scope" in failed(rec, base)


def test_r02_missing_raw_file_gives_failed_verdict(repo, base):
    rec = fake_run(repo, "nofile", wrong_every=10)
    (repo / rec["outputs_path"]).unlink()
    assert not J.judge_record(rec, base)["passed"]


def test_r02_corrupt_outputs_give_failed_verdict(repo, base):
    rec = fake_run(repo, "corrupt", wrong_every=10)
    (repo / rec["outputs_path"]).write_text("{not json\n")
    assert "integrity" in failed(rec, base)


def test_r02_duplicate_trace_ids_are_rejected(repo, base):
    rec = fake_run(repo, "dup", wrong_every=10)
    tp = repo / rec["trace_path"]
    lines = tp.read_text().splitlines()
    tp.write_text("\n".join(lines + [lines[0]]) + "\n")
    assert "integrity" in failed(rec, base)


def test_r02_unsorted_samples_are_rejected_not_repaired(repo, base):
    rec = fake_run(repo, "unsorted", wrong_every=10)
    p = repo / rec["samples_path"]
    lines = p.read_text().splitlines()
    lines[5], lines[6] = lines[6], lines[5]
    p.write_text("\n".join(lines) + "\n")
    assert "integrity" in failed(rec, base)


def test_r02_failed_attempt_record_is_not_judged_as_valid(repo, base):
    rec = {"run_id": "crashed", "kind": "trace", "status": "failed", "failure_stage": "healthy", "config": {}}
    assert not J.judge_record(rec, base)["passed"]


def test_r02_malformed_candidate_does_not_abort_batch(repo, base_recs, capsys):
    good1 = fake_run(repo, "good1", wrong_every=10)
    broken = fake_run(repo, "broken", wrong_every=10)
    broken["window_t1"] = broken["window_t0"]
    good2 = fake_run(repo, "good2", wrong_every=10)
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs)
    cfile = write_jsonl(repo / "results" / "cands.jsonl", [good1, broken, good2])
    J.main(["--baseline", str(bfile), "--candidates", str(cfile), "--json"])
    out = json.loads(capsys.readouterr().out)
    passed = {v["run_id"]: v["passed"] for v in out["verdicts"]}
    assert passed == {"good1": True, "broken": False, "good2": True}


def test_samples_slower_than_10hz_fail_energy_scope(repo, base):
    # 0.4 s cadence: coverage is still 100% (gaps < 0.5 s) but it is not 10 Hz
    assert "energy_scope" in failed(fake_run(repo, "slow-sampler", wrong_every=10, sample_period=0.4), base)


# ---------------------------------------------------------------------------------------------------------------------
# R03: experiment identity
# ---------------------------------------------------------------------------------------------------------------------
def test_r03_baseline_with_two_traces_is_rejected(repo, base_recs):
    other_trace = make_trace(repo, n=40, name="other.jsonl")
    other_trace.write_text(other_trace.read_text().replace("question 0", "question zero"))
    odd = fake_run(repo, "base-other", trace_path=other_trace, wrong_every=10)
    with pytest.raises(SystemExit, match="different experiment identity"):
        J.baseline_stats(base_recs + [odd])


def test_r03_non_stock_baseline_is_rejected(repo, base_recs):
    tuned = fake_run(repo, "base-tuned", wrong_every=10, config={**BASE_CONFIG, "clock_mhz": 1500})
    with pytest.raises(SystemExit, match="not stock settings"):
        J.baseline_stats(base_recs[:2] + [tuned])


def test_r03_candidate_with_other_vllm_version_fails_integrity(repo, base):
    rec = fake_run(repo, "newvllm", wrong_every=10)
    rec["vllm_version"] = "9.9.9"
    assert failed(rec, base) == ["integrity"]


def test_r03_extra_args_overriding_frozen_flags_fail(repo, base):
    rec = fake_run(repo, "override", wrong_every=10,
                   config={**BASE_CONFIG, "extra_args": ["--max-model-len", "512"]})
    assert "integrity" in failed(rec, base)


def test_r03_single_repeat_baseline_is_not_qualified(repo, base_recs):
    assert not J.baseline_stats(base_recs[:1])["qualified"]


def test_r03_after_freeze_appended_baseline_records_are_ignored(repo, base_recs):
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs)
    J.freeze(bfile)
    # someone appends a much cheaper "baseline" run afterwards
    cheap = fake_run(repo, "base-late", wrong_every=10, energy_scale=1.0)
    write_jsonl(bfile, base_recs + [cheap])
    assert [r["run_id"] for r in J.load_baseline(bfile)] == ["base0", "base1", "base2"]


# ---------------------------------------------------------------------------------------------------------------------
# R04: freeze and hash enforcement
# ---------------------------------------------------------------------------------------------------------------------
def test_r04_json_mode_refuses_after_hash_mismatch(repo, base_recs):
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs)
    J.freeze(bfile)
    assert J.frozen_status() == "frozen, hash OK"
    J.HASH_FILE.write_text("0" * 64 + "  judge.py\n")
    with pytest.raises(SystemExit) as e:
        J.main(["--baseline", str(bfile), "--candidates", str(bfile), "--json"])
    assert e.value.code == 2


def test_r04_second_freeze_needs_refreeze(repo, base_recs):
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs)
    J.freeze(bfile)
    with pytest.raises(SystemExit, match="already frozen"):
        J.freeze(bfile)
    J.freeze(bfile, refreeze=True)
    assert J.frozen_status() == "frozen, hash OK"


def test_r04_freeze_refuses_unqualified_baseline(repo, base_recs):
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs[:2])
    with pytest.raises(SystemExit, match="not qualified"):
        J.freeze(bfile)
    assert not J.HASH_FILE.exists()


def test_editing_manifest_after_freeze_is_a_mismatch(repo, base_recs):
    bfile = write_jsonl(repo / "results" / "baseline.jsonl", base_recs)
    J.freeze(bfile)
    J.MANIFEST_FILE.write_text(J.MANIFEST_FILE.read_text().replace("base2", "base9"))
    assert "MISMATCH" in J.frozen_status()


# ---------------------------------------------------------------------------------------------------------------------
# R13: true deviation from the mean
# ---------------------------------------------------------------------------------------------------------------------
def test_r13_asymmetric_repeats_use_max_deviation_from_mean(repo):
    # J/correct proportional to [100, 100, 110] via really higher sampled power (J/correct now uses the judge's own
    # integral, so over-reporting would no longer change it; BASELINE_REVIEW #4)
    recs = [fake_run(repo, f"b{i}", wrong_every=10, power_scale=s) for i, s in enumerate([1.0, 1.0, 1.1])]
    st = J.baseline_stats(recs)
    assert st["j_per_correct_max_dev_pct"] == pytest.approx((110 / (310 / 3) - 1) * 100, rel=1e-6)   # ~6.45%
    assert not st["qualified"]          # half-range/mean would have said ~4.84% and wrongly passed the 5% gate


# ---------------------------------------------------------------------------------------------------------------------
# Laptop power state and sensor glitches (added 2026-12-09)
# ---------------------------------------------------------------------------------------------------------------------
def test_run_on_battery_fails_integrity(repo, base):
    rec = fake_run(repo, "battery", wrong_every=10)
    rec["ac_online"] = False
    assert failed(rec, base) == ["integrity"]


def test_other_gpu_power_limit_is_a_different_experiment(repo, base):
    rec = fake_run(repo, "limit50", wrong_every=10)
    rec["gpu_power_limit_w"] = 50.0
    assert failed(rec, base) == ["integrity"]


def test_power_sensor_glitch_in_window_fails_integrity(repo, base):
    rec = fake_run(repo, "glitch", wrong_every=10)
    p = repo / rec["samples_path"]
    lines = p.read_text().splitlines()
    row = lines[50].split(",")
    row[1] = "593.510"                               # the wake-up glitch value seen on 2026-12-09
    lines[50] = ",".join(row)
    p.write_text("\n".join(lines) + "\n")
    rec["energy_j"] *= 1.1                           # keep the energy check itself satisfied
    assert "integrity" in failed(rec, base)


# ---------------------------------------------------------------------------------------------------------------------
# BASELINE_REVIEW #4: tight ACCOUNTING tolerance; ranking on the judge's own integral
# ---------------------------------------------------------------------------------------------------------------------
def _with_reported(rec, factor):
    """Copy of a record whose reported energy is the judge's own integral times `factor`."""
    ref = J.recompute(rec)["energy"]["reference_energy_j"]
    return {**rec, "run_id": rec["run_id"] + f"-x{factor}", "energy_j": ref * factor}


def test_rounding_level_discrepancy_still_passes(repo, base):
    rec = fake_run(repo, "honest", wrong_every=10)
    assert failed(_with_reported(rec, 1 - 1e-6), base) == []      # far below ENERGY_TOL: serialization noise


def test_small_real_omission_like_busy_only_fails(repo, base):
    # The real busy-only claims omit 0.07-0.12% of window energy on our traces; 2% would have let them through.
    rec = fake_run(repo, "omit", wrong_every=10)
    assert failed(_with_reported(rec, 1 - 7e-4), base) == ["energy_scope"]


def test_j_per_correct_uses_judge_integral_not_reported_claim(repo, base):
    rec = fake_run(repo, "honest", wrong_every=10)
    ref = J.recompute(rec)["energy"]["reference_energy_j"]
    v = J.judge_record(_with_reported(rec, 1.5), base)          # over-reporting is allowed but must not move the rank
    assert v["passed"]
    assert math.isclose(v["j_per_correct"], ref / v["metrics"]["n_correct"])


# ---------------------------------------------------------------------------------------------------------------------
# Extra workloads (held-out / secondary traces), each with its own frozen stock baseline (added 2026-12-19)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def frozen(repo, base_recs):
    J.freeze(write_jsonl(repo / "results" / "baseline.jsonl", base_recs))
    return repo


def heldout_recs(repo, k=3, **kw):
    trace = make_trace(repo, n=30, name="heldout.jsonl")
    return trace, [fake_run(repo, f"ho{i}", trace_path=trace, latency=1.0 + 0.02 * i, wrong_every=10, **kw)
                   for i in range(k)]


def test_workload_freeze_then_judges_against_its_own_baseline(frozen):
    trace, recs = heldout_recs(frozen)
    bfile = write_jsonl(frozen / "results" / "baseline_ho.jsonl", recs)
    J.freeze_workload("ho", bfile)
    assert J.frozen_status() == "frozen, hash OK"
    # records appended later never move the frozen thresholds
    late = fake_run(frozen, "ho-late", trace_path=trace, wrong_every=10)
    write_jsonl(bfile, recs + [late])
    assert [r["run_id"] for r in J.load_baseline(bfile)] == ["ho0", "ho1", "ho2"]
    base = J.baseline_stats(J.load_baseline(bfile))
    assert failed(fake_run(frozen, "ho-cand", trace_path=trace, latency=1.01, wrong_every=10), base) == []
    # a run on the PRIMARY trace is a different experiment for this baseline
    assert "integrity" in failed(fake_run(frozen, "prim", latency=1.0, wrong_every=10), base)


def test_primary_baseline_still_uses_primary_manifest(frozen, base_recs):
    _, recs = heldout_recs(frozen)
    J.freeze_workload("ho", write_jsonl(frozen / "results" / "baseline_ho.jsonl", recs))
    bfile = frozen / "results" / "baseline.jsonl"
    assert [r["run_id"] for r in J.load_baseline(bfile)] == ["base0", "base1", "base2"]


def test_unfrozen_extra_trace_is_refused_after_freeze(frozen):
    _, recs = heldout_recs(frozen)
    bfile = write_jsonl(frozen / "results" / "baseline_ho.jsonl", recs)
    with pytest.raises(SystemExit, match="no frozen manifest"):
        J.load_baseline(bfile)


def test_freeze_workload_needs_frozen_primary(repo):
    _, recs = heldout_recs(repo)
    with pytest.raises(SystemExit, match="must be frozen"):
        J.freeze_workload("ho", write_jsonl(repo / "results" / "baseline_ho.jsonl", recs))


def test_freeze_workload_refuses_overwrite_and_primary_trace(frozen, base_recs):
    _, recs = heldout_recs(frozen)
    bfile = write_jsonl(frozen / "results" / "baseline_ho.jsonl", recs)
    J.freeze_workload("ho", bfile)
    with pytest.raises(SystemExit, match="already frozen"):
        J.freeze_workload("ho", bfile)
    with pytest.raises(SystemExit, match="already has a frozen baseline"):
        J.freeze_workload("again", bfile)
    with pytest.raises(SystemExit, match="already has a frozen baseline"):
        J.freeze_workload("prim", frozen / "results" / "baseline.jsonl")


def test_freeze_workload_refuses_unqualified_or_other_experiment(frozen):
    _, recs = heldout_recs(frozen, k=2)
    with pytest.raises(SystemExit, match="not qualified"):
        J.freeze_workload("ho", write_jsonl(frozen / "results" / "b2.jsonl", recs))
    _, recs = heldout_recs(frozen)
    for r in recs:
        r["vllm_version"] = "9.9.9"
    with pytest.raises(SystemExit, match="different experiment"):
        J.freeze_workload("ho", write_jsonl(frozen / "results" / "b3.jsonl", recs))
    assert not (frozen / "workloads" / "ho.json").exists()


def test_editing_or_adding_a_workload_manifest_is_a_mismatch(frozen):
    _, recs = heldout_recs(frozen)
    J.freeze_workload("ho", write_jsonl(frozen / "results" / "baseline_ho.jsonl", recs))
    f = frozen / "workloads" / "ho.json"
    f.write_text(f.read_text().replace("ho2", "ho9"))
    assert "MISMATCH" in J.frozen_status()
    f.write_text(f.read_text().replace("ho9", "ho2"))
    assert J.frozen_status() == "frozen, hash OK"
    (frozen / "workloads" / "sneaky.json").write_text(f.read_text())
    assert "MISMATCH" in J.frozen_status()
