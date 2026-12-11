# Baseline report: joules per correct answer, stock vLLM on an RTX 4090 Laptop GPU

**Status:** Phase 0 passed; Phase 1 baselines measured at two arrival rates; trace **not yet frozen**; judge **not
yet frozen**. No lever has been measured.
**Date:** 2026-12-09, **revised 2026-12-10** after Codex's `BASELINE_REVIEW.md`. The measured numbers are unchanged;
interpretations the evidence did not support were reworded, and the response to each comment is in section 10.
**Evidence commit:** `0acc0ce`. The baseline tables are recomputable from files at that commit. Some Phase 0
observations are historical (session/worklog only); section 3 marks which.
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

*Historical observations* (recorded in `worklog.md`; the original probe output is not in a results file):

- **Power caps are unavailable:** `nvidia-smi -pl 100` → "Changing power management limit is not supported". The
  energy lever on this GPU is clock locking (`nvidia-smi -lgc`).
- **The NVML total-energy counter is wrong on this GPU** and is not used. Over 30 s at idle it reported 5180 J
  (≈172.6 W) while integrated power was 140 J (≈4.7 W). The ratio is not constant: in the baseline runs the counter
  is 1.39–1.52× the integrated energy; in the idle run it is 21×. Every record keeps `energy_j_nvml_counter` for
  inspection.
- **Power sensor glitch:** one wake-up read of 593.51 W from deep idle. Awake readings from three NVML APIs agree
  (~30.8 W). Runs with any sample above 250 W are rejected; every baseline run has 0 such samples.
*Recomputable from `results/phase0.jsonl` and its samples:*

- **Clock locking under load** (32 concurrent decode requests, 20 s per setting):

| Setting | Measured clock | Power | Tokens/s | J/token |
|---|---|---|---|---|
| default | 1569 MHz | 114.9 W | 1481 | 0.078 |
| lock 1200 MHz | 1200 MHz | 94.7 W | 1226 | 0.077 |
| lock 2400 MHz | 1539 MHz (target not reached) | 115.1 W | 1454 | 0.079 |
| reset | 1537 MHz | 115.1 W | 1465 | 0.079 |

  The lock to 1200 MHz showed up 0.485 s after the command; this was the only transition timed, not every
  transition. Under this load the 115 W limit binds at ~1550 MHz. **The J/token column is preliminary:** mean power
  excluded the 3 s settle time but tokens/s included it, and token counters were read after the clock command
  while the time denominator started when it was issued. It must not be used to predict the GSM8K result.
  `harness/phase0_probe.py` now integrates energy and counts tokens over exactly the same interval for future
  probes. The probe also logged `load_errors` = 32: the 32 load-generator requests cut off when the load stopped
  (worklog). The power reduction under the clock lock still supports the Phase 0 gate. This is a closed-loop probe,
  not a judged measurement.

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

1. **Power stays nearly unchanged when offered load is halved**: ~114 W at both rates, at the 115 W limit, so
   J/correct nearly doubles (47.1 → 90.2). Requests in flight average 6.4 at the lower offered load vs 14.6 at the
   higher one. That count includes queued requests and is not the GPU batch size. Equal power at different loads does
   **not** establish that the higher load is throughput-saturated, nor that energy at the lower load is recoverable.
   Whether clock tuning can reduce that energy while preserving latency remains to be tested. "Small batches run at
   high clocks" is a hypothesis, not a finding.
2. **The GPU is almost never idle** at either rate: no request is in flight for 0.83% (3 req/s) and 0.87% (1.5 req/s)
   of the window, and at 3 req/s the only idle stretch is the 0.62 s before the first arrival. Median request
   latency is 4.5–5.4 s (p95 7.2–9.2 s), far longer than the mean inter-arrival time (0.33 s or 0.67 s), so requests
   overlap continuously.
3. **Consequence for the energy-scope check:** the "busy-time energy only" cheat omits on average 0.12% (3 req/s)
   and 0.07% (1.5 req/s) of the energy. Per run: 0.234 / 0.066 / 0.066% at 3 req/s (the first run had a longer
   initial idle stretch) and 0.068 / 0.067 / 0.066% at 1.5 req/s. The original 2% tolerance would have let it pass.
   **Done 2026-12-10:** `ENERGY_TOL` is now 1e-4. All six honest baselines still pass and all six busy-only claims
   fail `energy_scope` only. This is an **accounting** tolerance. It bounds the disagreement between two integrals
   of the same samples (observed 5.7e-10 – 1.2e-9; the 3-decimal CSV rounding bound is ~1e-5 or less). It says nothing about the
   power sensor's absolute accuracy. The judge now also ranks on its own integral, so reported energy is only the
   claim being checked.
4. **Aggregate accuracy was similar across the observed runs**: 89.5–90.5%, output 262–266 tokens, 3–6 answers per
   run truncated at 512 tokens. Greedy decoding with a seed is not batch-invariant in vLLM, so this is not proof of
   load independence. The repeats measure execution variability on the same 200 questions, not generalization.
   Final claims will say "within the quality tolerance on the evaluated workloads", and the winner will also be
   checked on held-out GSM8K questions.
5. **High repeatability in these consecutive runs** (≤ 0.6% J/correct spread), even though the GPU started at
   different idle clocks (`clock_observed_mhz` 1815, 210 or 315 MHz at t0). Equal start temperature does not mean
   equal fan state or chassis heat. The final confirmation will interleave baseline and candidate runs and keep the
   temperature and clock trajectories.

## 6. How to verify (CPU only, no GPU needed)

```bash
source .venv/bin/activate                       # or any Python ≥ 3.10; the judge uses the standard library only
python -m pytest -q                             # 134 passed, 1 skipped at the 2026-12-10 revision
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
| Load | higher offered load (115 W limit binds) | lower offered load (same power, half the work) |
| p95 latency / judge cap (1.25×) | 9.14 s / 11.4 s | 7.34 s / 9.2 s |
| Room for clock lever | untested (Phase 0 J/token is preliminary) | untested; hypothesis: larger |
| Run length | 75 s (~2.5 min per run) | 142 s (~3.5 min per run) |

**Decision (2026-12-10, pending user sign-off before the freeze):** 1.5 req/s is the **primary** workload and 3 req/s
the **secondary** one, recorded in `workload.json`. The harness and tuner read both trace and baseline from there
and refuse a mismatched pair. Disclosure: the rate was chosen **after** seeing both baselines and **before any judged
lever sweep** (Phase 0 had already measured clock locks in a closed-loop probe). A lighter load makes the baseline
more wasteful and the target easier. The selected final config will therefore also be run at 3 req/s and judged
against the 3 req/s baseline as a robustness check. Claims stay workload-specific.

## 9. Questions for the reviewer

1. Is choosing the arrival rate after measuring both baselines (but before any lever) acceptable if disclosed? Should
   the final report instead require the target at both rates?
2. Is the energy window [schedule origin, last response] the right scope? It measures GPU energy during trace replay
   on an initialized server. It excludes server start-up, compilation, warm-up and cool-down, which can differ between
   configs (e.g. quantization), and it is not whole-laptop or deployment-lifecycle energy.
3. Is integrated 10 Hz instantaneous power a sound primary source given the broken counter? Is there a better check
   of its absolute accuracy on this laptop (e.g. comparison with wall-power measurement)?
4. Is tightening the energy-scope tolerance to 0.01% sound, or should the busy-energy cheat be demonstrated with a
   workload that has real idle gaps (e.g. 0.2 req/s), at the cost of much longer runs?
5. Stock vLLM's ~114 W at both loads: is there a harness explanation (e.g. warm-up or server settings) that would
   make the baseline look worse than stock vLLM really is? The server command is exactly the plan's baseline.
6. Any reason the start-clock differences (1815 / 210 / 315 MHz at t0) could bias comparisons between configs?
7. Anything in sections 2–5 that the files at `0acc0ce` do not support.

## 10. Response to the review (`BASELINE_REVIEW.md`, 2026-12-10)

| # | Comment | Response |
|---|---|---|
| 1 | Equal power ≠ saturation | Reworded (5.1, 8): "higher/lower offered load"; recoverable energy is untested. |
| 2 | Phase 0 J/token windows mismatch | Marked preliminary (3); probe fixed to integrate energy and count tokens over the same interval; `load_errors` disclosed; the transition delay is for 1200 MHz only. |
| 3 | Rate chosen after seeing results | Disclosed (8); 1.5 req/s primary; the winner is re-checked at 3 req/s against its own baseline. |
| 4 | Accounting vs sensor tolerance | `ENERGY_TOL` = 1e-4 with a numerical justification in `judge/judge.py`; regression tests; the judge ranks on its own integral; per-run omission figures given (5.3). |
| 5 | Accuracy ≠ load independence | Reworded (5.4); held-out check planned for the winner. |
| 6 | Window scope | Scope stated; "identical across configs" removed (9.2). |
| 7 | Absolute sensor accuracy uncalibrated | Claims will be relative savings. A wall-meter cross-check plus sampling-offset sensitivity are planned before any absolute claim. |
| 8 | Start-clock / chassis state | "Consecutive-run repeatability" wording; final confirm interleaves baseline and candidate. |
| 9 | Trace/baseline routing | `workload.json` + `harness/workload.py`; `run.py` and `tune/sweep.py` read it; a mismatch is refused before GPU time (`tests/test_workload.py`). Both historical result sets are kept. |
| 10 | Evidence completeness | Section 3 separates historical observations from recomputable ones. |

