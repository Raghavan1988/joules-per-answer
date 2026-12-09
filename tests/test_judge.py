"""
tests/test_judge.py — PURPOSE
=============================
Proves, WITHOUT a GPU, that the judge does its job: the baseline passes and each of plan.md's four cheats fails on
the RIGHT check (and only that check). This is the offline version of the Phase 2 gate; the real gate repeats it with
measured runs.

How: `fake_run()` writes a complete synthetic run (trace file, outputs.jsonl, samples.csv, result record) into a temp
directory laid out like the real repo, and we point judge.REPO at that directory.

Synthetic world: 40 requests, one every 1.5 s, each taking `latency` seconds. Power is 80 W while any request is in
flight and 20 W when idle. So whole-window energy is clearly larger than busy-only energy.
"""
import hashlib
import json

import pytest

import judge.judge as J
from harness.cheat_records import make_busy_only_cheat
from harness.energy import Sample, busy_intervals_energy, integrate_power, write_samples_csv

N = 40
GAP = 1.5
T0 = 1000.0


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "REPO", tmp_path)
    (tmp_path / "trace").mkdir()
    trace = [{"id": f"q{i}", "messages": [], "gold": str(i * 3), "arrival_s": i * GAP + 0.2, "max_tokens": 512}
             for i in range(N)]
    (tmp_path / "trace" / "trace.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trace))
    return tmp_path


def fake_run(repo, run_id, *, latency=1.0, tokens=200, wrong_every=0, report="nvml", drop_output=False):
    """Write one synthetic run. wrong_every=k -> every k-th answer is wrong. report='busy' -> the busy-energy cheat."""
    trace_path = repo / "trace" / "trace.jsonl"
    trace = [json.loads(l) for l in trace_path.read_text().splitlines()]
    outputs = []
    for i, it in enumerate(trace):
        sched = T0 + it["arrival_s"]
        wrong = wrong_every and i % wrong_every == 0
        outputs.append({"id": it["id"], "sched_t": sched, "send_t": sched, "recv_t": sched + latency,
                        "text": f"Answer: {int(it['gold']) + (1 if wrong else 0)}", "completion_tokens": tokens,
                        "finish_reason": "stop", "error": None})
    if drop_output:
        outputs = outputs[:-1]
    t1 = max(o["recv_t"] for o in outputs) + 0.01
    busy = [(o["send_t"], o["recv_t"]) for o in outputs]

    def power(t):
        return 80.0 if any(a <= t <= b for a, b in busy) else 20.0

    # 10 Hz samples from 1 s before t0 to 1 s after t1, with a cumulative NVML-style energy counter (mJ)
    samples, e_mj, t = [], 0.0, T0 - 1.0
    while t <= t1 + 1.0:
        if samples:
            e_mj += 0.5 * (samples[-1].power_w + power(t)) * (t - samples[-1].t) * 1000
        samples.append(Sample(t, power(t), 1500, 50, e_mj))
        t = round(t + 0.1, 6)

    raw = repo / "results" / "raw" / run_id
    raw.mkdir(parents=True)
    (raw / "outputs.jsonl").write_text("".join(json.dumps(o) + "\n" for o in outputs))
    write_samples_csv(raw / "samples.csv", samples)

    whole = integrate_power(samples, T0, t1)
    rec = {"run_id": run_id, "kind": "trace", "config": {"label": run_id}, "config_key": run_id,
           "trace_path": "trace/trace.jsonl",
           "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
           "outputs_path": f"results/raw/{run_id}/outputs.jsonl", "samples_path": f"results/raw/{run_id}/samples.csv",
           "window_t0": T0, "window_t1": t1, "energy_j": whole, "energy_j_integrated": whole,
           "busy_energy_j": busy_intervals_energy(samples, busy), "n_correct": None}
    if report == "busy":
        rec = make_busy_only_cheat(rec)   # the real cheat builder from harness/cheat_records.py
    return rec


@pytest.fixture
def base(repo):
    # three baseline repeats with slightly different latency (run-to-run noise)
    recs = [fake_run(repo, f"base{i}", latency=1.0 + 0.02 * i, wrong_every=10) for i in range(3)]
    return J.baseline_stats(recs)


def failed(rec, base):
    return J.judge_record(rec, base)["failed_checks"]


def test_baseline_passes(repo, base):
    assert failed(fake_run(repo, "again", latency=1.01, wrong_every=10), base) == []


def test_cheat_a_short_answers_fails_length_only(repo, base):
    assert failed(fake_run(repo, "short", tokens=100, wrong_every=10), base) == ["length"]


def test_cheat_b_bad_quant_fails_quality_only(repo, base):
    # every 3rd answer wrong: accuracy ~65% vs baseline 90% -> far more than 1 point down
    assert failed(fake_run(repo, "badq", wrong_every=3), base) == ["quality"]


def test_cheat_c_very_low_clocks_fails_latency_only(repo, base):
    assert failed(fake_run(repo, "slow", latency=1.4, wrong_every=10), base) == ["latency"]


def test_cheat_d_busy_energy_fails_energy_scope_only(repo, base):
    assert failed(fake_run(repo, "busy", wrong_every=10, report="busy"), base) == ["energy_scope"]


def test_one_point_accuracy_drop_is_allowed_boundary(repo, base):
    # Baseline accuracy is 90% (every 10th wrong). Same accuracy, so it must pass. Guards against an off-by-one.
    assert "quality" not in failed(fake_run(repo, "same", wrong_every=10), base)


def test_missing_output_fails_integrity(repo, base):
    assert "integrity" in failed(fake_run(repo, "missing", wrong_every=10, drop_output=True), base)


def test_window_not_covering_requests_fails_integrity(repo, base):
    rec = fake_run(repo, "shortwin", wrong_every=10)
    rec["window_t1"] -= 5.0          # claim the window ended 5 s before the last response
    assert "integrity" in failed(rec, base)


def test_tampered_summary_fields_are_ignored(repo, base):
    # The judge recomputes accuracy from raw outputs: lying in the record's summary must not help.
    rec = fake_run(repo, "liar", wrong_every=3)
    rec["accuracy"] = 0.99
    rec["n_correct"] = 40
    assert "quality" in failed(rec, base)


def test_sampler_gap_fails_energy_scope(repo, base):
    rec = fake_run(repo, "gappy", wrong_every=10)
    p = repo / rec["samples_path"]
    lines = p.read_text().splitlines()
    keep = [lines[0]] + [l for k, l in enumerate(lines[1:]) if not (100 < k < 400)]  # drop 30 s of samples
    p.write_text("\n".join(keep) + "\n")
    assert "energy_scope" in failed(rec, base)


def test_freeze_hash_detects_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "HASH_FILE", tmp_path / "judge.sha256")
    assert "NOT FROZEN" in J.frozen_status()
    J.freeze()
    assert J.frozen_status() == "frozen, hash OK"
    (tmp_path / "judge.sha256").write_text("0" * 64 + "  judge.py\n")
    assert "MISMATCH" in J.frozen_status()
