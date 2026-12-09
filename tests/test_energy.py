"""
tests/test_energy.py — PURPOSE
==============================
Unit tests for the energy maths in harness/energy.py, using synthetic samples with known answers:
  * constant power P over T seconds must integrate to P*T joules, even when window edges fall between samples
  * a power ramp must integrate exactly (trapezoid rule is exact for linear functions)
  * coverage drops when the sampler has a gap
  * busy-time-only energy (the cheat) is smaller than whole-window energy when there are idle gaps
  * samples round-trip through CSV unchanged (the judge re-reads this file)
"""
import pytest

from harness.energy import (Sample, busy_intervals_energy, coverage, integrate_power, merge_intervals,
                            read_samples_csv, write_samples_csv)


def make_samples(t_start, t_end, power_fn, hz=10):
    n = int(round((t_end - t_start) * hz)) + 1
    return [Sample(t_start + i / hz, power_fn(t_start + i / hz), 1500, 50, None) for i in range(n)]


def test_constant_power_integrates_exactly():
    s = make_samples(0, 100, lambda t: 40.0)
    # window edges deliberately NOT on sample times
    assert integrate_power(s, 10.03, 70.07) == pytest.approx(40.0 * 60.04, rel=1e-9)


def test_linear_ramp_integrates_exactly():
    s = make_samples(0, 10, lambda t: 10 + 5 * t)      # 10 W -> 60 W
    # integral of 10+5t from 2 to 8 = 10*6 + 2.5*(64-4) = 210
    assert integrate_power(s, 2, 8) == pytest.approx(210.0, rel=1e-9)


def test_empty_or_reversed_window():
    s = make_samples(0, 10, lambda t: 50)
    assert integrate_power(s, 5, 5) == 0.0
    assert integrate_power(s, 6, 5) == 0.0
    assert integrate_power([], 0, 1) == 0.0


def test_coverage_full_and_with_gap():
    s = make_samples(0, 100, lambda t: 50)
    assert coverage(s, 0, 100) == pytest.approx(1.0)
    gappy = [x for x in s if not (40 < x.t < 60)]       # 20 s hole
    # uncovered = 20 s gap minus the 0.5 s allowance -> ~19.5 % missing
    assert coverage(gappy, 0, 100) == pytest.approx(1 - 19.6 / 100, abs=0.01)


def test_merge_intervals():
    assert merge_intervals([(5, 7), (0, 2), (1, 3), (7, 8)]) == [(0, 3), (5, 8)]


def test_busy_energy_is_less_than_whole_window():
    s = make_samples(0, 100, lambda t: 30.0)            # flat 30 W
    busy = busy_intervals_energy(s, [(10, 20), (15, 30), (50, 60)])  # union = 20 + 10 = 30 s
    assert busy == pytest.approx(30.0 * 30, rel=1e-9)
    assert busy < integrate_power(s, 0, 100)


def test_csv_roundtrip(tmp_path):
    s = [Sample(1.0, 33.3, 1500, 45.0, 1000.0), Sample(1.1, 34.4, 1500, 45.5, None)]
    p = tmp_path / "s.csv"
    write_samples_csv(p, s)
    back = read_samples_csv(p)
    assert back[0].power_w == pytest.approx(33.3) and back[0].energy_mj == 1000.0
    assert back[1].energy_mj is None
