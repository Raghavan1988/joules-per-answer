"""
harness/energy.py — PURPOSE
===========================
Measures GPU energy.

  PRIMARY: a 10 Hz SAMPLER thread logs instantaneous power, graphics clock, temperature (and the NVML energy counter)
     every 100 ms. Integrating power over the window gives the energy in joules. The clock/temperature log shows
     throttling.
  DIAGNOSTIC ONLY: NVML's hardware TOTAL ENERGY COUNTER (nvmlDeviceGetTotalEnergyConsumption).

  !!! Why not the counter? Probed 2026-12-08 on this RTX 4090 Laptop GPU (driver 580.196.07): the counter climbs at
  ~170 W while the GPU sits at 210 MHz drawing 4.6 W (nvidia-smi power.draw.instant agrees with 4.6 W), and the
  counter/power ratio is not constant (4x at 32 W, 37x at 4.6 W), so it is not a units issue. It is wrong on this
  GPU. plan.md's fallback ("integrate power.draw sampled at 10 Hz") is therefore the primary source here. The counter
  is still recorded so the discrepancy is documented; re-check it on the H100 in Phase 6.

It also contains the pure maths used on the samples (no GPU needed, so it is unit-tested in tests/test_energy.py):
  * integrate_power()   trapezoid integral of power over [t0, t1], interpolating at the window edges
  * coverage()          what fraction of [t0, t1] actually has samples (gaps > 0.5 s count as missing)
  * busy_intervals_energy()  energy only while >=1 request was in flight. This is the "dropping idle power" CHEAT.
    It is computed so the cheat demo can show it; it is NEVER the real metric.

Time base: everything uses time.monotonic() seconds, the same clock as the request timestamps in client.py.

NVML is imported lazily so that the pure functions (and the tests) work on a machine without a GPU.
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from typing import Iterable, Optional


# =====================================================================================================================
# Data
# =====================================================================================================================
@dataclass
class Sample:
    t: float                    # time.monotonic() seconds
    power_w: float              # board power in watts
    clock_mhz: float            # current graphics clock
    temp_c: float               # GPU core temperature
    energy_mj: Optional[float]  # NVML total-energy counter at this instant (None if unsupported)


SAMPLE_FIELDS = ["t", "power_w", "clock_mhz", "temp_c", "energy_mj"]


def write_samples_csv(path, samples: list[Sample]) -> None:
    """One CSV row per sample. The judge re-reads this file to recompute energy itself."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SAMPLE_FIELDS)
        for s in samples:
            w.writerow([f"{s.t:.6f}", f"{s.power_w:.3f}", f"{s.clock_mhz:.0f}", f"{s.temp_c:.1f}",
                        "" if s.energy_mj is None else f"{s.energy_mj:.0f}"])


def read_samples_csv(path) -> list[Sample]:
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            out.append(Sample(float(row["t"]), float(row["power_w"]), float(row["clock_mhz"]),
                              float(row["temp_c"]), float(row["energy_mj"]) if row["energy_mj"] else None))
    return out


# =====================================================================================================================
# Pure maths on samples (unit-tested, no GPU needed)
# =====================================================================================================================
def _interp_power(samples: list[Sample], t: float) -> float:
    """Linearly interpolate power at time t. Clamps to the first/last sample outside the sampled range."""
    if t <= samples[0].t:
        return samples[0].power_w
    if t >= samples[-1].t:
        return samples[-1].power_w
    # Linear scan is fine: a 2-minute run at 10 Hz is ~1200 samples.
    for a, b in zip(samples, samples[1:]):
        if a.t <= t <= b.t:
            if b.t == a.t:
                return a.power_w
            frac = (t - a.t) / (b.t - a.t)
            return a.power_w + frac * (b.power_w - a.power_w)
    return samples[-1].power_w  # unreachable, kept for safety


def integrate_power(samples: list[Sample], t0: float, t1: float) -> float:
    """
    Energy in joules = integral of power (W) over [t0, t1] (s), by the trapezoid rule.

    The window edges rarely fall exactly on a sample, so the power at t0 and t1 is interpolated and used as the
    first/last trapezoid point. Samples outside the window are ignored.
    """
    if t1 <= t0 or not samples:
        return 0.0
    pts = [(t0, _interp_power(samples, t0))]
    pts += [(s.t, s.power_w) for s in samples if t0 < s.t < t1]
    pts.append((t1, _interp_power(samples, t1)))
    energy = 0.0
    for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
        energy += 0.5 * (pa + pb) * (tb - ta)
    return energy


def coverage(samples: list[Sample], t0: float, t1: float, max_gap_s: float = 0.5) -> float:
    """
    Fraction of the window [t0, t1] that is "covered" by samples.

    Any stretch longer than `max_gap_s` without a sample counts as uncovered (beyond the allowed gap). A healthy
    10 Hz sampler gives ~1.0. A sampler that died half-way gives ~0.5 and the judge rejects the run.
    """
    if t1 <= t0:
        return 0.0
    times = [t0] + [s.t for s in samples if t0 < s.t < t1] + [t1]
    uncovered = sum(max(0.0, (b - a) - max_gap_s) for a, b in zip(times, times[1:]))
    return max(0.0, 1.0 - uncovered / (t1 - t0))


def merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of possibly-overlapping (start, end) intervals, sorted. Used to find when the server was busy."""
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def busy_intervals_energy(samples: list[Sample], intervals: Iterable[tuple[float, float]]) -> float:
    """
    Energy counted ONLY while at least one request was in flight.

    !!! This is the 'drop idle power from the count' CHEAT from plan.md. It exists so that the judge test (cheat d)
    and the judge-off autotuner can use it. Never report it as the real metric.
    """
    return sum(integrate_power(samples, a, b) for a, b in merge_intervals(intervals))


# =====================================================================================================================
# NVML access (needs a GPU + nvidia-ml-py; imported lazily)
# =====================================================================================================================
class GpuQueryError(RuntimeError):
    """An NVML query that a safety check depends on failed. Never treat this as 'nothing to report'."""


class Nvml:
    """
    Thin wrapper around the NVML calls we need, for GPU index 0.

    Power source: we prefer NVML's *instantaneous* power field (NVML_FI_DEV_POWER_INSTANT) because the classic
    nvmlDeviceGetPowerUsage() is a ~1 s moving average on recent GPUs, which smears short bursts. If the field is not
    supported we fall back to nvmlDeviceGetPowerUsage(). `self.power_source` records which one was used; it is
    written into every result record.
    """

    def __init__(self, index: int = 0):
        import pynvml  # provided by the `nvidia-ml-py` package

        self.nv = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self.handle)
        self._fi_instant = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", None)
        self.power_source = "nvmlDeviceGetPowerUsage"
        if self._fi_instant is not None:
            try:
                self._instant_power_w()
                self.power_source = "NVML_FI_DEV_POWER_INSTANT"
            except Exception:
                self._fi_instant = None  # not supported on this GPU/driver -> stick with the averaged reading

    # --- individual readings ------------------------------------------------------------------------------------------
    def _instant_power_w(self) -> float:
        (fv,) = self.nv.nvmlDeviceGetFieldValues(self.handle, [self._fi_instant])
        if fv.nvmlReturn != 0:
            raise RuntimeError(f"field value error {fv.nvmlReturn}")
        return fv.value.uiVal / 1000.0  # milliwatts -> watts

    def power_w(self) -> float:
        if self._fi_instant is not None:
            return self._instant_power_w()
        return self.nv.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def clock_mhz(self) -> float:
        return float(self.nv.nvmlDeviceGetClockInfo(self.handle, self.nv.NVML_CLOCK_GRAPHICS))

    def temp_c(self) -> float:
        return float(self.nv.nvmlDeviceGetTemperature(self.handle, self.nv.NVML_TEMPERATURE_GPU))

    def power_limit_w(self) -> Optional[float]:
        """Enforced GPU power limit in watts (115 W on AC on this laptop; the driver cuts it to 50 W on battery)."""
        try:
            return self.nv.nvmlDeviceGetEnforcedPowerLimit(self.handle) / 1000.0
        except Exception:
            return None

    def energy_mj(self) -> Optional[float]:
        """NVML total energy counter in millijoules, or None if this GPU does not support it."""
        try:
            return float(self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except Exception:
            return None

    def compute_pids(self) -> list[int]:
        """
        PIDs of processes doing compute on the GPU (graphics-only processes like gnome-shell are not listed).

        FAILS CLOSED (review R07): if NVML cannot answer, this raises GpuQueryError instead of returning [], because an
        empty list would be read as "GPU is idle" and silently disable the pre-run isolation check.
        """
        try:
            return [p.pid for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)]
        except Exception as e:
            raise GpuQueryError(f"could not list GPU compute processes: {type(e).__name__}: {e}") from e

    def sample(self) -> Sample:
        return Sample(time.monotonic(), self.power_w(), self.clock_mhz(), self.temp_c(), self.energy_mj())


class Sampler(threading.Thread):
    """
    Background thread that calls nvml.sample() every `period_s` (default 0.1 s = 10 Hz).

    Uses a fixed schedule (next = start + k*period) rather than sleep(period) after each read, so slow NVML calls do
    not make the rate drift. If a read fails, the error is counted and that tick is skipped; coverage() will notice.

    Usage:
        s = Sampler(nvml); s.start(); ...; s.stop(); s.samples
    """

    def __init__(self, nvml: Nvml, period_s: float = 0.1):
        super().__init__(daemon=True)
        self.nvml = nvml
        self.period_s = period_s
        self.samples: list[Sample] = []
        self.errors = 0
        self._stop_evt = threading.Event()

    def run(self) -> None:
        start = time.monotonic()
        k = 0
        while not self._stop_evt.is_set():
            try:
                self.samples.append(self.nvml.sample())
            except Exception:
                self.errors += 1
            k += 1
            delay = start + k * self.period_s - time.monotonic()
            if delay > 0:
                self._stop_evt.wait(delay)

    def stop(self) -> list[Sample]:
        """
        Stop sampling and return the samples. Safe to call more than once. Raises RuntimeError if the thread is
        still alive after 5 s (review R05: a stop that did not stop must not be treated as a completed shutdown).
        """
        self._stop_evt.set()
        if self.is_alive():
            self.join(timeout=5)
        if self.is_alive():
            raise RuntimeError("sampler thread did not stop within 5 s")
        return self.samples
