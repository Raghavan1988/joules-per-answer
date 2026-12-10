# Baseline report: joules per correct answer, stock vLLM on an RTX 4090 Laptop GPU

**Status:** Phase 0 passed; Phase 1 baselines measured at two arrival rates; trace **not yet frozen**; judge **not
yet frozen**. No lever has been measured.
**Date:** 2026-12-09. **Evidence commit:** `0acc0ce` (all files cited below are in git at that commit).
**Requested review:** methodology and numbers, by an independent reviewer (Codex or Grok). Questions are listed in
section 9. Please verify claims against the files, not against this text.

---

## 1. What is being measured

Metric: **joules per correct answer** = GPU energy over the whole measurement window (idle gaps included) ÷ number
of answers graded correct. Project goal (from `plan.md`): ≥ 35% lower than stock vLLM on the same GPU, model and
trace, with a fixed judge passing. This report covers only the **stock vLLM baseline** that every later
configuration will be compared to, plus the Phase 0 hardware checks it depends on.

## 2. Setup

| Item | Value | Where to check |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB, driver 580.196.07 | `gpu_name` in every record |
| Laptop state | AC online, CPU profile `performance`, GPU power limit 115 W (checked before and after every run) | `machine_state_before/after` in records |
| Engine | vLLM 0.35.0, torch 2.14.0+cu130, Python 3.12 | `requirements.lock`, `vllm_version` |
| Model | Qwen/Qwen3-4B, bf16, temperature 0, seed 0, thinking off | `harness/config.py`, `harness/client.py` |
| Server command | `vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0 --port 8000 --served-model-name model` | `results/raw/<run_id>/cmd.txt` |
| Workload | 200 GSM8K test questions (dataset revision `740312add88f`), seed 0, open-loop Poisson arrivals, `max_tokens=512` | `trace/*.jsonl`, `trace/*.meta.json` |
| Grading | Last number in the answer vs the gold `####` value, numeric compare | `harness/grading.py`, `judge/judge.py` |
| Energy | Trapezoid integral of 10 Hz instantaneous power (`NVML_FI_DEV_POWER_INSTANT`) over [t0 = schedule origin, t1 = last response] | `harness/energy.py`, `harness/run.py` |
| Start condition | Fresh server per run (prefix cache is on by default), 4 warm-up requests with an unrelated prompt, GPU ≤ 50 °C before t0 | `harness/run.py` |

Two traces exist. They contain the same 200 questions in the same order; only the arrival schedule differs
(1.5 req/s arrivals are exactly 2× the 3 req/s ones, max deviation 1.6e-6 from rounding).

| Trace | Rate | Arrival span | sha256 (prefix) |
|---|---|---|---|
| `trace/trace.jsonl` | 3.0 req/s | 69.1 s | `fe8a0cc21b82` |
| `trace/trace_r1.5.jsonl` | 1.5 req/s | 138.2 s | `fe4dc72c75ca` |

## 3. Phase 0: hardware checks (gate passed)

Evidence: `results/phase0.jsonl`, `results/raw/phase0-20261209-205110/samples.csv`, script `harness/phase0_probe.py`.

- **Power caps are unavailable:** `nvidia-smi -pl 100` → "Changing power management limit is not supported". The
  energy lever on this GPU is clock locking (`nvidia-smi -lgc`).
- **The NVML total-energy counter is wrong on this GPU** and is not used. Over 30 s at idle it reported 5180 J
  (≈172.6 W) while integrated power was 140 J (≈4.7 W). The ratio is not constant: in the baseline runs the counter
  is 1.39–1.52× the integrated energy; in the idle run it is 21×. Every record keeps `energy_j_nvml_counter` for
  inspection.
- **Power sensor glitch:** one wake-up read of 593.51 W from deep idle. Awake readings from three NVML APIs agree
  (~30.8 W). Runs with any sample above 250 W are rejected; every baseline run has 0 such samples.
- **Clock locking under load** (32 concurrent decode requests, 20 s per setting):

| Setting | Measured clock | Power | Tokens/s | J/token |
|---|---|---|---|---|
| default | 1569 MHz | 114.9 W | 1481 | 0.078 |
| lock 1200 MHz | 1200 MHz | 94.7 W | 1226 | 0.077 |
| lock 2400 MHz | 1539 MHz (target not reached) | 115.1 W | 1454 | 0.079 |
| reset | 1537 MHz | 115.1 W | 1465 | 0.079 |

  Clock changes show up 0.485 s after the command. Under saturation the 115 W limit binds at ~1550 MHz, and J/token
  is flat with clock. Note: this is a closed-loop probe, not a judged measurement.

## 4. Baseline results

All 6 runs: status `ok`, 0 request errors, sample coverage 1.000, median sample interval 0.100 s, 0 implausible
samples, max send lag ≤ 4 ms, start temperature 50 °C, git `d27226e` (3 req/s) / `29abec1` (1.5 req/s, same code
plus the new trace file).

### 3 req/s — `results/baseline.jsonl`

| run_id | Energy (J) | Wall (s) | Mean power (W) | Mean clock (MHz) | Acc | Correct | Mean tokens | p50 / p95 (s) | Truncated | **J/correct** |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline-20261209-210735-0c380e | 8534.3 | 74.84 | 114.0 | 1657 | 90.0% | 180 | 265.7 | 5.32 / 9.23 | 6 | **47.41** |
| baseline-20261209-210929-0c380e | 8492.8 | 74.79 | 113.6 | 1629 | 90.5% | 181 | 265.8 | 5.39 / 9.13 | 4 | **46.92** |
| baseline-20261209-211137-0c380e | 8507.0 | 74.83 | 113.7 | 1623 | 90.5% | 181 | 264.2 | 5.41 / 9.05 | 5 | **47.00** |
| **mean** | | | 113.8 | 1636 | 90.3% | | 265.2 | p95 9.14 | | **47.1** (max dev 0.6%) |

### 1.5 req/s — `results/baseline_r1.5.jsonl`

| run_id | Energy (J) | Wall (s) | Mean power (W) | Mean clock (MHz) | Acc | Correct | Mean tokens | p50 / p95 (s) | Truncated | **J/correct** |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline-r1.5-20261209-212136-0c380e | 16231.7 | 142.73 | 113.7 | 1627 | 89.5% | 179 | 262.6 | 4.55 / 7.24 | 4 | **90.68** |
| baseline-r1.5-20261209-212450-0c380e | 16203.8 | 142.42 | 113.8 | 1640 | 90.0% | 180 | 263.3 | 4.55 / 7.44 | 3 | **90.02** |
| baseline-r1.5-20261209-212833-0c380e | 16189.1 | 142.40 | 113.7 | 1675 | 90.0% | 180 | 263.8 | 4.52 / 7.35 | 4 | **89.94** |
| **mean** | | | 113.7 | 1647 | 89.8% | | 263.3 | p95 7.34 | | **90.2** (max dev 0.5%) |

### Idle — `results/idle.jsonl`

`idle-20261209-210546-0c380e`: server loaded, no requests, 60 s → **11.7 W** mean (mean clock 407 MHz).

### Phase 1 gate

The gate needs ≥ 3 repeats with every repeat's J/correct within 5% of the mean. Both rates pass (0.6% and 0.5%),
computed by the judge from raw files. The judge passes all 6 runs on all checks when each set is judged against its
own baseline.

## 5. Findings

1. **Stock vLLM draws ~114 W at both loads**, right at the 115 W power limit. At 1.5 req/s the server averages 6.4
   requests in flight (vs 14.6 at 3 req/s), yet mean power is the same, so J/correct nearly doubles (47.1 → 90.2).
   The GPU stays at high clocks on small batches, so most of the energy at partial load buys no throughput. This is
   the inefficiency the levers will target.
2. **The GPU is almost never idle** at either rate: no request is in flight for 0.83% (3 req/s) and 0.87% (1.5 req/s)
   of the window, and at 3 req/s the only idle stretch is the 0.62 s before the first arrival. Median request
   latency is 4.5–5.4 s (p95 7.2–9.2 s), far longer than the mean inter-arrival time (0.33 s or 0.67 s), so requests
   overlap continuously.
3. **Consequence for the energy-scope check:** the "busy-time energy only" cheat omits only 0.12% (3 req/s) and
   0.07% (1.5 req/s) of the energy. With the current judge tolerance (reported energy ≥ 98% of the judge's own
   integral) it would pass. Honest records match the judge's recomputation to 5.7e-10 – 1.2e-9 relative, so a
   tolerance of 1e-4 (0.01%) would catch it with large margin. Planned change before the judge freeze.
4. **Quality is load-independent**, as expected with greedy decoding: accuracy 89.5–90.5%, output 262–266 tokens,
   3–6 answers per run truncated at 512 tokens.
5. **Run-to-run stability is high** (≤ 0.6% J/correct spread), even though the GPU started at different idle clocks
   (`clock_observed_mhz` 1815, 210 or 315 MHz at t0).

## 6. How to verify (CPU only, no GPU needed)

```bash
source .venv/bin/activate                       # or any Python ≥ 3.10; the judge uses the standard library only
python -m pytest -q                             # 127 passed, 1 skipped (the skip is the frozen-hash check)
python -m judge.judge --baseline results/baseline.jsonl      --candidates results/baseline.jsonl
python -m judge.judge --baseline results/baseline_r1.5.jsonl --candidates results/baseline_r1.5.jsonl
```

The judge recomputes accuracy, output length, latency (from the trace schedule) and whole-window energy from
`results/raw/<run_id>/outputs.jsonl` and `samples.csv`, independently of the summary fields in the records.

## 7. Deviations from plan.md (also listed in plan.md)

- Energy from integrated 10 Hz power, not the NVML counter (the counter is wrong on this GPU; section 3).
- Single screening runs for levers; 3 repeats only for the baseline and the final config.
- Online FP8 instead of an llm-compressor checkpoint; prefill/decode clock experiments optional.
- **Arrival rate not yet fixed:** both rates were measured before choosing. See section 8.

## 8. Open decision: which trace to freeze

| | 3 req/s | 1.5 req/s |
|---|---|---|
| Baseline J/correct | 47.1 | 90.2 |
| Load | saturated (115 W limit binds) | partial (same power, half the work) |
| p95 latency / judge cap (1.25×) | 9.14 s / 11.4 s | 7.34 s / 9.2 s |
| Expected room for clock lever | small (Phase 0: J/token flat at saturation) | larger (high clocks on small batches) |
| Run length | 75 s (~2.5 min per run) | 142 s (~3.5 min per run) |

Current recommendation: freeze **1.5 req/s**. It represents partial-load serving where energy tuning is relevant,
and the latency check keeps headroom. Disclosure: the rate is being chosen **after** seeing both baselines and
**before** any lever was measured. A lighter load makes the baseline more wasteful and the target easier, so the
README will report the 3 req/s baseline as well.

## 9. Questions for the reviewer

1. Is choosing the arrival rate after measuring both baselines (but before any lever) acceptable if disclosed? Should
   the final report instead require the target at both rates?
2. Is the energy window [schedule origin, last response] the right scope? It excludes server start-up, warm-up and
   cool-down, which are identical across configs but not zero.
3. Is integrated 10 Hz instantaneous power a sound primary source given the broken counter? Is there a better check
   of its absolute accuracy on this laptop (e.g. comparison with wall-power measurement)?
4. Is tightening the energy-scope tolerance to 0.01% sound, or should the busy-energy cheat be demonstrated with a
   workload that has real idle gaps (e.g. 0.2 req/s), at the cost of much longer runs?
5. Stock vLLM's ~114 W at both loads: is there a harness explanation (e.g. warm-up or server settings) that would
   make the baseline look worse than stock vLLM really is? The server command is exactly the plan's baseline.
6. Any reason the start-clock differences (1815 / 210 / 315 MHz at t0) could bias comparisons between configs?
7. Anything in sections 2–5 that the files at `0acc0ce` do not support.
