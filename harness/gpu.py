"""
harness/gpu.py — PURPOSE
========================
Privileged GPU controls, the GPU lock, and pre-run safety checks.

Clock locking (`nvidia-smi -lgc`) needs root. Every privileged call here uses `sudo -n` (non-interactive), which works
because of the narrow sudoers rule from AGENTS.md ("Privileged commands", option B, installed 2026-12-08). If it is
refused, the call fails IMMEDIATELY with a PrivilegeError; it never hangs waiting for a password.
Automated runs REQUIRE option B (review R14). Manual `! sudo nvidia-smi ...` commands are only for Phase 0 probing;
the harness never trusts a clock state it did not set and verify itself.

Safety guarantees:
  * `gpu_lock()`: an exclusive file lock, so two harness invocations can never measure at the same time (review R07:
    a process query alone is not mutual exclusion).
  * `locked_clocks()`: resets clocks BEFORE every run (locked or not), so a stale lock from a crash can't leak into a
    "default clocks" run, and ALWAYS resets afterwards. If a reset fails, it raises MachineStateUnknown, and sweeps
    stop instead of measuring on an unknown clock state (review R14 / R08).
  * `assert_gpu_idle()`: refuses to measure while another process computes on the GPU. A failed query also refuses
    (fails closed, review R07).
  * `wait_for_temp()`: every run starts from the same temperature (plan.md: thermal throttling on laptops).
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import time
from pathlib import Path
from typing import Iterator, Optional

GPU_INDEX = "0"
LOCK_PATH = Path(os.environ.get("JOULES_GPU_LOCK", "/tmp/joules-per-answer-gpu0.lock"))


class PrivilegeError(RuntimeError):
    """Raised when `sudo -n nvidia-smi ...` is refused."""


class MachineStateUnknown(RuntimeError):
    """
    Cleanup failed (clock reset refused, server processes survived, GPU not released). Later measurements would run on
    an unknown machine state, so sweeps must STOP, not continue to the next config.
    """


def _sudo_nvidia_smi(*args: str) -> str:
    cmd = ["sudo", "-n", "nvidia-smi", "-i", GPU_INDEX, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise PrivilegeError(
            f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}\n"
            f"Automated runs need the passwordless sudoers rule for nvidia-smi (AGENTS.md, option B)."
        )
    return proc.stdout


def lock_clocks(mhz: int) -> None:
    """Lock the graphics clock to exactly `mhz` (min = max). The driver snaps it to the nearest supported step."""
    _sudo_nvidia_smi("-lgc", f"{mhz},{mhz}")


def reset_clocks() -> None:
    """Undo any clock lock (back to driver-managed boost behaviour)."""
    _sudo_nvidia_smi("-rgc")


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Exclusive, non-blocking lock on GPU 0 for the whole measurement. Raises RuntimeError if another run holds it."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another harness run holds {LOCK_PATH}; refusing to measure concurrently") from None
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the flock


@contextlib.contextmanager
def locked_clocks(mhz: Optional[int]) -> Iterator[None]:
    """
    with locked_clocks(1500): ...   -> reset, lock at 1500 MHz, ... , ALWAYS reset afterwards.
    with locked_clocks(None): ...   -> reset (must succeed), ... , reset again afterwards.

    A failed reset raises MachineStateUnknown. If the body also raised, the original exception is attached as the
    cause and is not lost.
    """
    try:
        reset_clocks()                       # establish a known state, even for "default clocks" runs
    except PrivilegeError as e:
        raise MachineStateUnknown(f"could not reset clocks before the run: {e}") from e
    body_error: Optional[BaseException] = None
    try:
        if mhz is not None:
            lock_clocks(mhz)
            # Clock changes take a moment to show up in clocks.gr. Phase 0 measures that delay; 2 s is a safe default.
            time.sleep(2.0)
        yield
    except BaseException as e:
        body_error = e
        raise
    finally:
        try:
            reset_clocks()
        except PrivilegeError as e:
            msg = f"clock reset after the run FAILED; GPU may still be locked: {e}"
            if body_error is not None:
                msg += f" (while handling {type(body_error).__name__}: {body_error})"
            # The ORIGINAL failure (if any) becomes the explicit cause, so it is never lost behind the reset error.
            raise MachineStateUnknown(msg) from (body_error or e)


def assert_gpu_idle(nvml, timeout_s: float = 60.0) -> None:
    """
    Wait up to `timeout_s` for the GPU to have no compute processes (e.g. a previous vLLM still releasing memory),
    then raise if it is still busy. Graphics-only processes (gnome-shell) do not count. A failed NVML query raises
    GpuQueryError (it is never read as "idle").
    """
    deadline = time.monotonic() + timeout_s
    while True:
        pids = nvml.compute_pids()
        if not pids:
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"GPU is busy with compute processes {pids}; refusing to measure. "
                               f"Stop them (or wait) and retry.")
        time.sleep(2.0)


def wait_for_temp(nvml, max_temp_c: float, timeout_s: float = 900.0, poll_s: float = 2.0) -> float:
    """
    Block until GPU temperature <= max_temp_c. Returns the temperature at which we started.
    Raises TimeoutError if the GPU never cools enough (fan profile changed? ambient too hot? raise the threshold
    for ALL runs, not just this one, and note it in worklog.md).
    """
    deadline = time.monotonic() + timeout_s
    t = nvml.temp_c()
    last_print = 0.0
    while t > max_temp_c:
        if time.monotonic() > deadline:
            raise TimeoutError(f"GPU stayed at {t:.0f}°C > {max_temp_c}°C for {timeout_s:.0f}s")
        if time.monotonic() - last_print > 30:
            print(f"[gpu] cooling: {t:.0f}°C -> target ≤{max_temp_c:.0f}°C")
            last_print = time.monotonic()
        time.sleep(poll_s)
        t = nvml.temp_c()
    return t
