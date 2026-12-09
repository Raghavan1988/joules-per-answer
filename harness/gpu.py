"""
harness/gpu.py — PURPOSE
========================
Privileged GPU controls and pre-run safety checks.

Clock locking (`nvidia-smi -lgc`) needs root. Agents cannot type a sudo password, so every privileged call here uses
`sudo -n` (non-interactive): it either succeeds because the user installed the narrow sudoers rule described in
AGENTS.md ("Privileged commands", option B), or it fails IMMEDIATELY with a PrivilegeError that tells the user the
exact command to run by hand. It never hangs waiting for a password.

Safety guarantees:
  * `locked_clocks()` is a context manager that ALWAYS resets clocks on exit (normal exit, exception or Ctrl-C),
    so a crashed sweep never leaves the laptop stuck at 600 MHz.
  * `assert_gpu_idle()` refuses to start a measurement while another process is computing on the GPU.
  * `wait_for_temp()` makes every run start from the same temperature (plan.md: thermal throttling on laptops).
"""
from __future__ import annotations

import contextlib
import subprocess
import time
from typing import Iterator, Optional

GPU_INDEX = "0"


class PrivilegeError(RuntimeError):
    """Raised when `sudo -n nvidia-smi ...` is refused. The message contains the command for the user to run."""


def _sudo_nvidia_smi(*args: str) -> str:
    cmd = ["sudo", "-n", "nvidia-smi", "-i", GPU_INDEX, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        human = "sudo nvidia-smi -i 0 " + " ".join(args)
        raise PrivilegeError(
            f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}\n"
            f"Either run it yourself (in Claude Code: `! {human}`) or install the narrow sudoers rule from AGENTS.md."
        )
    return proc.stdout


def lock_clocks(mhz: int) -> None:
    """Lock the graphics clock to exactly `mhz` (min = max). The driver snaps it to the nearest supported step."""
    _sudo_nvidia_smi("-lgc", f"{mhz},{mhz}")


def reset_clocks() -> None:
    """Undo any clock lock (back to driver-managed boost behaviour)."""
    _sudo_nvidia_smi("-rgc")


@contextlib.contextmanager
def locked_clocks(mhz: Optional[int]) -> Iterator[None]:
    """
    with locked_clocks(1500): ...   -> clocks locked inside, ALWAYS reset afterwards.
    with locked_clocks(None): ...   -> no lock; we still reset first so a stale lock from a crash can't leak in.

    The reset-before for None means the baseline also needs sudo -n to work. If it doesn't, the baseline still runs
    (we only warn), because the baseline must not depend on root.
    """
    if mhz is None:
        try:
            reset_clocks()
        except PrivilegeError as e:
            print(f"[gpu] warning: could not reset clocks before an unlocked run ({e}). "
                  f"Make sure no clock lock is active (nvidia-smi -q -d CLOCK).")
        yield
        return
    lock_clocks(mhz)
    try:
        # Clock changes take a moment to show up in clocks.gr. Phase 0 measures that delay; 2 s is a safe default.
        time.sleep(2.0)
        yield
    finally:
        reset_clocks()


def assert_gpu_idle(nvml, timeout_s: float = 60.0) -> None:
    """
    Wait up to `timeout_s` for the GPU to have no compute processes (e.g. a previous vLLM still releasing memory),
    then raise if it is still busy. Graphics-only processes (gnome-shell) do not count.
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
