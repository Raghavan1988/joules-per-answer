"""
tests/test_harness_lifecycle.py — PURPOSE
=========================================
Failure-injection tests for the measurement lifecycle in harness/run.py and harness/gpu.py, with no GPU and no vLLM
(everything hardware-facing is replaced by small fakes). Covers CODEX_REVIEW.md:

  R05  the sampler thread is stopped when replay fails, and partial samples are kept on disk
  R06  stop_server() kills the server's whole process group even after the parent has exited (REAL processes)
  R07  a failed NVML process query refuses to measure (never read as "idle"); two runs cannot hold the GPU lock
  R08  every attempt appends exactly one record; failures record stage + error and no invented metrics; a cleanup
       failure after a good measurement keeps the raw evidence and raises MachineStateUnknown
  R14  a failed clock reset raises MachineStateUnknown (no silent "unlocked" baseline), keeping the original error
  plus: a successful attempt ends its window at the last response and records energy from the samples;
        the machine-state check refuses battery / wrong CPU profile / reduced GPU power limit, and a state change
        during the run fails the attempt.
"""
import contextlib
import json
import os
import subprocess
import time

import pytest

from harness import gpu
from harness import run as R
from harness.config import Config
from harness.energy import GpuQueryError, Nvml, Sample


# ---------------------------------------------------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------------------------------------------------
class FakeNvml:
    name, power_source = "FAKE GPU", "fake"

    def sample(self):
        return Sample(time.monotonic(), 50.0, 1500, 45, None)

    def energy_mj(self):
        return None

    def compute_pids(self):
        return []

    def clock_mhz(self):
        return 1500.0

    def temp_c(self):
        return 45.0

    def power_limit_w(self):
        return 115.0


class FakeProc:
    pid = 999999


@pytest.fixture
def harness_env(tmp_path, monkeypatch):
    """Point raw output at tmp, replace every hardware/process call with a fake, and track sampler threads."""
    trace = tmp_path / "trace.jsonl"
    items = [{"id": f"q{i}", "messages": [{"role": "user", "content": "x"}], "gold": "1", "arrival_s": 0.01 * i,
              "max_tokens": 8} for i in range(3)]
    trace.write_text("".join(json.dumps(i) + "\n" for i in items))
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "RAW_DIR", tmp_path / "results" / "raw")
    monkeypatch.setattr(R, "find_vllm_bin", lambda: "/fake/vllm")
    monkeypatch.setattr(R, "vllm_version", lambda: "0.0-test")
    monkeypatch.setattr(R, "git_sha", lambda: "test")
    monkeypatch.setattr(R, "Nvml", lambda idx=0: FakeNvml())
    monkeypatch.setattr(gpu, "LOCK_PATH", tmp_path / "gpu.lock")
    monkeypatch.setattr(gpu, "locked_clocks", lambda mhz: contextlib.nullcontext())
    monkeypatch.setattr(gpu, "_ac_online", lambda: True)
    monkeypatch.setattr(gpu, "_cpu_profile", lambda: "performance")
    monkeypatch.setattr(R, "start_server", lambda *a, **k: FakeProc())
    monkeypatch.setattr(R, "wait_healthy", lambda *a, **k: 1.0)
    monkeypatch.setattr(R.client, "warmup", lambda *a, **k: None)
    monkeypatch.setattr(R.gpu, "wait_for_temp", lambda *a, **k: 45.0)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)          # skip pre/post-roll waits
    samplers = []

    class TrackedSampler(R.Sampler):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            samplers.append(self)
    monkeypatch.setattr(R, "Sampler", TrackedSampler)
    stops = []
    monkeypatch.setattr(R, "stop_server", lambda proc, nvml: stops.append(proc))
    return {"trace": trace, "out": tmp_path / "results" / "out.jsonl", "samplers": samplers, "stops": stops,
            "tmp": tmp_path}


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


async def good_replay(base_url, items, max_tokens=None, timeout_s=0, on_t0=None):
    t0 = time.monotonic()
    on_t0(t0)
    outs = []
    for it in items:
        s = t0 + it["arrival_s"]
        outs.append({"id": it["id"], "sched_t": s, "send_t": s, "recv_t": s + 0.05, "text": "Answer: 1",
                     "completion_tokens": 5, "finish_reason": "stop", "error": None})
    # make sure the sampler has a few samples inside the window
    end = time.monotonic() + 0.35
    while time.monotonic() < end:
        pass
    return t0, outs


# ---------------------------------------------------------------------------------------------------------------------
# R05 / R08: failures during the run
# ---------------------------------------------------------------------------------------------------------------------
def test_r05_replay_failure_stops_sampler_records_failure_and_cleans_up(harness_env, monkeypatch):
    async def boom(*a, **k):
        k["on_t0"](time.monotonic())
        raise RuntimeError("replay exploded")
    monkeypatch.setattr(R.client, "replay", boom)

    with pytest.raises(RuntimeError, match="replay exploded"):
        R.run_once(Config(), harness_env["out"], harness_env["trace"])

    assert harness_env["samplers"] and all(not s.is_alive() for s in harness_env["samplers"])   # R05
    assert len(harness_env["stops"]) == 1                                                       # server stopped
    (rec,) = records(harness_env["out"])                                                        # R08: one record
    assert rec["status"] == "failed" and rec["failure_stage"] == "measure"
    assert "replay exploded" in rec["error"]
    assert "energy_j" not in rec and "j_per_correct" not in rec                                 # no invented metrics
    assert (harness_env["tmp"] / rec["samples_path"]).exists()                                  # partial evidence


def test_r08_startup_failure_is_recorded_with_its_stage(harness_env, monkeypatch):
    def dead(*a, **k):
        raise RuntimeError("vLLM exited with code 1 during startup")
    monkeypatch.setattr(R, "wait_healthy", dead)
    with pytest.raises(RuntimeError):
        R.run_once(Config(), harness_env["out"], harness_env["trace"])
    (rec,) = records(harness_env["out"])
    assert rec["status"] == "failed" and rec["failure_stage"] == "healthy"
    assert harness_env["stops"], "server must still be stopped after a startup failure"


def test_r08_cleanup_failure_after_good_measurement_keeps_evidence(harness_env, monkeypatch):
    monkeypatch.setattr(R.client, "replay", good_replay)

    def bad_stop(proc, nvml):
        raise gpu.MachineStateUnknown("server process group survived SIGKILL")
    monkeypatch.setattr(R, "stop_server", bad_stop)
    with pytest.raises(gpu.MachineStateUnknown):
        R.run_once(Config(), harness_env["out"], harness_env["trace"])
    (rec,) = records(harness_env["out"])
    assert rec["status"] == "failed" and rec["failure_stage"] == "cleanup"
    outputs = (harness_env["tmp"] / rec["outputs_path"]).read_text().splitlines()
    assert len(outputs) == 3, "raw outputs must be written before teardown"


def test_successful_attempt_window_ends_at_last_response(harness_env, monkeypatch):
    monkeypatch.setattr(R.client, "replay", good_replay)
    rec = R.run_once(Config(), harness_env["out"], harness_env["trace"])
    assert rec["status"] == "ok"
    outs = [json.loads(l) for l in (harness_env["tmp"] / rec["outputs_path"]).read_text().splitlines()]
    assert rec["window_t1"] == max(o["recv_t"] for o in outs)
    assert rec["energy_j"] > 0 and rec["n_correct"] == 3
    assert all(not s.is_alive() for s in harness_env["samplers"])
    assert records(harness_env["out"])[0]["status"] == "ok"


# ---------------------------------------------------------------------------------------------------------------------
# R06: real process-group cleanup
# ---------------------------------------------------------------------------------------------------------------------
def test_r06_stop_server_kills_group_after_parent_exit():
    # Parent shell exits at once; its background child (which ignores SIGINT, as non-interactive sh does for `&`
    # jobs) keeps running in the same new session/process group. stop_server must still kill it.
    proc = subprocess.Popen(["sh", "-c", "sleep 60 & exit 0"], start_new_session=True)
    proc.wait(timeout=5)
    assert R._group_alive(proc.pid, proc), "test setup: child should still be alive"
    R.stop_server(proc, None, grace_s=1.0, kill_wait_s=5.0)
    assert not R._group_alive(proc.pid, proc)


def test_r06_stop_server_normal_shutdown():
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    R.stop_server(proc, None, grace_s=5.0)
    assert proc.poll() is not None


# ---------------------------------------------------------------------------------------------------------------------
# R07: fail-closed queries and mutual exclusion
# ---------------------------------------------------------------------------------------------------------------------
def test_r07_failed_process_query_refuses_to_measure():
    class BrokenNv:
        @staticmethod
        def nvmlDeviceGetComputeRunningProcesses(h):
            raise OSError("NVML gone")
    n = object.__new__(Nvml)
    n.nv, n.handle = BrokenNv, None
    with pytest.raises(GpuQueryError):
        n.compute_pids()
    with pytest.raises(GpuQueryError):
        gpu.assert_gpu_idle(n, timeout_s=0)


def test_r07_gpu_lock_is_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "LOCK_PATH", tmp_path / "gpu.lock")
    with gpu.gpu_lock():
        with pytest.raises(RuntimeError, match="another harness run"):
            with gpu.gpu_lock():
                pass
    with gpu.gpu_lock():      # released afterwards
        pass


# ---------------------------------------------------------------------------------------------------------------------
# R14: clock reset failures
# ---------------------------------------------------------------------------------------------------------------------
def test_r14_reset_failure_before_unlocked_run_is_fatal(monkeypatch):
    def refuse(*args):
        raise gpu.PrivilegeError("sudo: a password is required")
    monkeypatch.setattr(gpu, "_sudo_nvidia_smi", refuse)
    with pytest.raises(gpu.MachineStateUnknown):
        with gpu.locked_clocks(None):
            pytest.fail("must not run the body on an unverified clock state")


def test_r14_reset_failure_after_body_error_keeps_original(monkeypatch):
    calls = []

    def smi(*args):
        calls.append(args)
        if args == ("-rgc",) and len(calls) > 2:        # first reset and the lock succeed; final reset fails
            raise gpu.PrivilegeError("refused")
    monkeypatch.setattr(gpu, "_sudo_nvidia_smi", smi)
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    with pytest.raises(gpu.MachineStateUnknown) as e:
        with gpu.locked_clocks(1500):
            raise ValueError("measurement failed")
    assert isinstance(e.value.__cause__, ValueError)          # original failure kept as the explicit cause
    assert "measurement failed" in str(e.value)
    assert ("-lgc", "1500,1500") in calls


def test_locked_clocks_always_resets_on_success(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu, "_sudo_nvidia_smi", lambda *a: calls.append(a))
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    with gpu.locked_clocks(1200):
        pass
    assert calls == [("-rgc",), ("-lgc", "1200,1200"), ("-rgc",)]


# ---------------------------------------------------------------------------------------------------------------------
# Machine state (laptop on AC, fixed CPU profile, normal GPU power limit)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ac,profile,limit,msg", [
    (False, "performance", 50.0, "AC adapter not online"),
    (True, "power-saver", 115.0, "CPU profile"),
    (True, "performance", 50.0, "GPU power limit"),
])
def test_machine_state_check_refuses_bad_state(monkeypatch, ac, profile, limit, msg):
    monkeypatch.setattr(gpu, "_ac_online", lambda: ac)
    monkeypatch.setattr(gpu, "_cpu_profile", lambda: profile)
    nv = FakeNvml()
    nv.power_limit_w = lambda: limit
    with pytest.raises(gpu.MachineStateError, match=msg):
        gpu.check_machine_state(nv, "before")


def test_battery_refuses_before_starting_server(harness_env, monkeypatch):
    monkeypatch.setattr(gpu, "_ac_online", lambda: False)
    monkeypatch.setattr(R, "start_server", lambda *a, **k: pytest.fail("must not start the server on battery"))
    with pytest.raises(gpu.MachineStateError):
        R.run_once(Config(), harness_env["out"], harness_env["trace"])
    (rec,) = records(harness_env["out"])
    assert rec["status"] == "failed" and rec["failure_stage"] == "preflight"


def test_unplugging_during_run_fails_the_attempt(harness_env, monkeypatch):
    states = iter([True, False])                     # on AC before the run, on battery after it
    monkeypatch.setattr(gpu, "_ac_online", lambda: next(states))
    monkeypatch.setattr(R.client, "replay", good_replay)
    with pytest.raises(gpu.MachineStateError, match="after the run"):
        R.run_once(Config(), harness_env["out"], harness_env["trace"])
    (rec,) = records(harness_env["out"])
    assert rec["status"] == "failed" and rec["failure_stage"] == "record"
    assert rec["machine_state_before"]["ac_online"] is True
