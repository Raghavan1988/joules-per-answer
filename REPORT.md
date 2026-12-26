# Project report: joules per correct answer

**Covers:** 8 to 25 December 2026, up to commit `e0d9c15`. **Written:** 26 December 2026.
**Hardware and model:** Qwen3-4B on vLLM 0.35.0, NVIDIA RTX 4090 Laptop GPU (16 GB).

This report collects the design, every judged run, every decision and every failure in one place. All 35 judged runs were
re-judged from their raw files while writing it. Numbers from profiles, probes and tuning logs are quoted from
[worklog.md](worklog.md), which holds the full dated record. "Modelled" marks a calculated value that was not measured.

## Contents

1. [Summary](#1-summary)
2. [Question, metric and targets](#2-question-metric-and-targets)
3. [Setup](#3-setup)
4. [How energy is measured](#4-how-energy-is-measured)
5. [The judge](#5-the-judge)
6. [Baselines](#6-baselines)
7. [Settings: how configuration B was found](#7-settings-how-configuration-b-was-found)
8. [Profiling: where the time goes](#8-profiling-where-the-time-goes)
9. [The custom kernel](#9-the-custom-kernel)
10. [Predictions against results](#10-predictions-against-results)
11. [Decision log](#11-decision-log)
12. [Failures, invalid data and fixes](#12-failures-invalid-data-and-fixes)
13. [What we learnt](#13-what-we-learnt)
14. [Limits](#14-limits)
15. [What is not done](#15-what-is-not-done)
16. [Timeline](#16-timeline)
17. [How to check this report](#17-how-to-check-this-report)
- [Appendix A: every judged run](#appendix-a-every-judged-run)
- [Appendix B: first kernel benchmark, 20 December](#appendix-b-first-kernel-benchmark-20-december)
- [Appendix C: deciding kernel benchmark, 25 December](#appendix-c-deciding-kernel-benchmark-25-december)

## 1. Summary

**Tuning existing vLLM settings cut GPU energy per correct answer by 37.8%. The custom kernel added nothing.**

| Configuration | What it is | Mean J/correct | Range | Result |
|---|---|---:|---:|---|
| A | Stock vLLM | 90.21 | 89.94 to 90.68 | Reference |
| **B** | FP8 weights, Marlin backend, clock locked at 650 MHz (driver applies 660) | **56.11** | 55.09 to 56.67 | **37.8% saving**, 3 of 3 repeats pass |
| C | B plus the custom Triton kernel | not run | – | Kernel stopped before integration |

- **Target:** the 35% target is met on the primary workload. The 50% stretch target is not.
- **Range of the saving:** 37.0% when B's worst repeat is compared with A's best, and 39.2% the other way round.
- **Kernel:** the energy-tuned Triton kernel is 7.7% faster than Marlin per decoder layer at 660 MHz, but uses 4.5% more
  energy. It met the stopping rule fixed five days earlier, so work stopped.
- **Still open:** B has not been tested on the held-out questions or at 3 requests/s. The judge-off versus judge-on demo has
  not been run. The concurrency and speculative decoding levers have not been measured.

## 2. Question, metric and targets

**Research question.** How should the decode kernel and the GPU clock be chosen together to reduce energy without breaking
limits on quality and latency?

**Metric.** Joules per correct answer: GPU energy over the whole replay, idle gaps included, divided by the number of
answers graded correct. Energy per token is only a supporting number, because a configuration can look efficient per token
while giving longer or worse answers.

| Saving | Formula | Status |
|---|---|---|
| Settings | `1 − E_B / E_A` | **37.8%** |
| Kernel (planned headline) | `1 − E_C / E_B` | No measured value |
| Combined | `1 − E_C / E_A` | No measured value |

**Why a judge is needed.** A tuner told only to minimise joules can cheat with shorter answers, a worse model, very slow
serving, or by leaving idle energy out of the count.

**Dates.** Demo on 28 December 2026. Final code and worklog on 31 December 2026.

## 3. Setup

| Item | Value |
|---|---|
| Machine | Razer Blade 18, native Linux |
| GPU | RTX 4090 Laptop, 16 GB, driver 580.196.07, 115 W limit on AC |
| Engine | vLLM 0.35.0 (tag `v0.35.0`, commit `4cc0dd4c…`), torch 2.14.0+cu130, Python 3.12, pinned in `requirements.lock` |
| Model | Qwen/Qwen3-4B, bf16, temperature 0, seed 0, thinking off |
| Stock command | `vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0` |
| Power state | AC online, CPU profile `performance`, 115 W GPU limit, checked before and after every run |
| Start condition | Fresh server, 4 unrelated warm-up requests, GPU at or below 50 °C |

**Workloads.** All use GSM8K test questions, Poisson arrivals and a 512-token output limit.

| Name | File | Questions | Rate | Role |
|---|---|---|---:|---|
| Primary | `trace/trace_r1.5.jsonl` | 200, seed 0 | 1.5/s | Main claims |
| Secondary (H2) | `trace/trace.jsonl` | Same 200 | 3/s | Robustness to load |
| Held-out (H1) | `trace/heldout_r1.5.jsonl` | 200 others, no overlap | 1.5/s | Robustness to questions |
| Prefill, decode | `trace/prefill.jsonl`, `trace/decode.jsonl` | – | – | Built, never used |

A third held-out set (H3) covers kernel shapes: batch sizes 11 to 16 and an lm_head-like matrix. It was never needed, because
the kernel stopped first.

**Hardware checks (Phase 0, passed 9 December)**
- Power caps are refused on this laptop, so clock locking is the only power control.
- Under heavy load, locking at 1200 MHz cut power from 114.9 W to 94.7 W. A change took 0.485 s to appear.
- A 2400 MHz lock was never reached. The 115 W limit holds the clock near 1550 MHz.
- Energy per token was flat across clocks in this probe, but its time windows did not match, so that figure is preliminary.

## 4. How energy is measured

- **Source:** instantaneous power sampled at 10 Hz and integrated with the trapezoid rule.
- **Window:** from the start of the request schedule to the last response. Server start-up, warm-up and cool-down are outside it.
- **The built-in energy counter is not used.** At idle it reported about 172.6 W while the GPU drew about 4.7 W, and the error is
  not a constant ratio. It is recorded only as a diagnostic.
- **Sensor glitch:** one reading of 593.51 W appears when the GPU wakes. The judge rejects any run with a sample above 250 W.
- **Idle power** with the server loaded is 11.7 W.
- **Accuracy:** the sensor has not been checked against a wall meter. Relative savings are the claim, not absolute joules.

## 5. The judge

The judge is one standard-library file. It recomputes everything from raw outputs and power samples, and the tuner can only call
it as a separate process. It is frozen by hash.

| Check | Rule | Limit on the primary workload | Cheat it blocks |
|---|---|---:|---|
| Quality | Accuracy at least baseline − 1 point | 88.8% | Bad quantization |
| Latency | p95 at most 1.25 × baseline | 9.18 s | Very slow serving |
| Length | Mean tokens at least 95% of baseline | 250.1 | Cut-off answers |
| Energy scope | Reported energy covers the whole window, within 0.01% | – | Dropping idle energy |
| Integrity | Frozen trace, schedule, prompts, engine version and power state | – | Changing the experiment |

**Planted cheats (10 December).** Each failed the check it was meant to fail.

| Cheat | Accuracy | p95 | J/correct | Failed on |
|---|---:|---:|---:|---|
| Output limit halved to 256 | 52.5% | 4.54 s | 154.08 | Quality, length |
| Smaller model standing in for bad quantization (Qwen3-0.6B) | 64.0% | 1.23 s | 100.89 | Quality, length |
| bf16 at 600 MHz | 91.0% | 20.01 s | 58.97 | Latency |
| Idle energy left out | 89.5% | 7.24 s | 90.68 | Energy scope (omits 0.0675%) |

**The 4-bit model was not a cheat.** A rerun with the official Qwen3-4B-AWQ scored 90.5%, above the baseline. It failed only the
length rule, by about 0.1 token, and saved 6.5%. The rule was left as frozen.

**One approved change after the freeze (19 December).** The judge could not judge the extra workloads against their own baselines.
Per-workload manifests were added. Thresholds did not change, and old and new code gave byte-identical verdicts on all 33
trace records that existed then. The judge hash moved from `835f1586…` to `a563965e…`.

## 6. Baselines

| Workload | Mean J/correct | Range | Max deviation | Accuracy | p95 |
|---|---:|---:|---:|---:|---:|
| Primary, 1.5/s | 90.21 | 89.94 to 90.68 | 0.5% | 89.8% | 7.34 s |
| Secondary, 3/s | 47.11 | 46.92 to 47.41 | 0.6% | 90.3% | 9.14 s |
| Held-out questions, 1.5/s | 89.11 | 88.76 to 89.69 | 0.7% | 93.7% | 7.93 s |

**Stock vLLM draws about 114 W at both rates.** Halving the load barely changes power, so energy per answer nearly doubles. At least one
request is in flight for over 99% of the window at either rate.

**Disclosure:** 1.5 requests/s was chosen as primary after both baselines were seen, but before any judged lever run. It leaves more
room for savings, so it is the easier target.

## 7. Settings: how configuration B was found

These are single screening runs on the primary workload. Appendix A has the full detail.

| Clock (MHz) | bf16 | FP8 (CUTLASS) | FP8 with Marlin |
|---|---|---|---|
| Default | 90.21 (reference) | 85.82, +4.9% | – |
| 1800 | 89.73, +0.5% | 83.03, +8.0% | – |
| 1500 | 83.62, +7.3% | 72.88, +19.2% | – |
| 1200 | 72.27, +19.9% | 63.08, +30.1% | – |
| 900 | 66.62, **fails latency** | 57.68, +36.1% | 60.24, +33.2% |
| 750 | – | 55.53, +38.4% | 56.41, +37.5% |
| 660 | – | – | 54.76, +39.3% |
| 600 | 58.97, **fails latency** | 51.88, **fails latency** | – |

- **The clock sets the energy.** The window is fixed by the request schedule at about 142 s, so energy is close to mean power times
  that time.
- **FP8 buys time, not energy.** Alone it saves 4.9%. It makes steps faster, which keeps latency legal at low clocks.
- **FP8 KV cache** showed no clear effect in one run: 16,018 J against 16,049 J without it.
- **Marlin** skips a conversion step and was about 0.7 s faster at p95 at the same clock. That lets it run at 660 MHz.

**The deciding test (19 December)** used three interleaved repeats of the two best candidates.

| Candidate | Mean J/correct | Range | Passes | p95 |
|---|---:|---:|---:|---:|
| **FP8, Marlin, 650 MHz** | **56.11** | 55.09 to 56.67 | **3 of 3** | 8.66 to 8.83 s |
| FP8, CUTLASS, 750 MHz | 56.14 | 54.79 to 57.34 | 1 of 3 | 8.78 to 9.49 s |

The two tie on energy, but only the first reliably meets the 9.18 s limit. It became B. Compared with A, mean power fell 37.5% and total
energy 37.4%, accuracy was 90.5% against 89.8%, and energy per output token fell from 0.308 J to 0.188 J.

## 8. Profiling: where the time goes

Profiles cover 60 seconds of the primary workload. Bandwidth is modelled bytes divided by measured kernel time, against a measured
read peak of 561.3 GB/s.

| | bf16, default | bf16, 900 | FP8, default | FP8, 900 | **B: Marlin, 660** |
|---|---:|---:|---:|---:|---:|
| Kernel time per step (ms) | 17.01 | 24.92 | 11.07 | 17.43 | **18.25** |
| Weight multiplication per step (ms) | 15.31 | 21.24 | 9.36 | 13.80 | **14.10** |
| Per-layer bandwidth, % of peak | 94% | 67% | 81% | 54% | **53%** |
| Mean running batch | 5.9 | 8.6 | 4.0 | 6.2 | 6.5 |

- **Stock decode is limited by reading weights.** Weight multiplications take 90.0% of kernel time and attention 6.2%.
- **Faster steps do not create idle time.** Kernels fill about 59 of every 60 seconds in each profile where this was logged.
- **At low clocks the bandwidth is not used.** In B the per-layer multiplications run at 53% of peak. This was the gap the kernel targeted.

## 9. The custom kernel

**Target.** The 144 per-layer weight multiplications, with FP8 weights and bf16 activations, at batch sizes 1 to 10. Attention, FP8 KV cache,
an FP8 output layer and fused norms were considered and set aside ([kernel/PROPOSAL.md](kernel/PROPOSAL.md)). The expected gain was
3 to 6% beyond B, and only if the kernel allowed a clock near or below 600 MHz without more power.

**Correctness.** All 49 test cases passed on both variants.

**First benchmark (20 December, tuned for speed).** One decoder layer, batch sizes 1, 4 and 8, against Marlin:

| Locked clock | Time | Energy per call |
|---:|---:|---:|
| 1800 MHz (power-limited) | −5.2 to −5.5% | −1.0 to −2.1% |
| 1200 MHz | −7.9 to −8.4% | +6.7 to +9.8% |
| 900 MHz | −8.3 to −8.8% | +2.6 to +8.3% |
| 660 MHz | −10.2 to −10.5% | +4.5 to +6.3% |
| 500 MHz | −10.2 to −10.7% | +4.4 to +8.2% |

**Stopping rule (fixed 20 December, before new results).** One more iteration, tuned for energy, with a variant that avoids padding small
batches. Stop if no layer shape uses at least 3% less energy than Marlin at 660 MHz. Integrate only if the whole layer is also at least 3% lower.

**Deciding benchmark (25 December, tuned for energy).** Averaged over batch sizes 1, 4, 8 and 10:

| Shape | Marlin (µJ) | Tensor-core (µJ) | Energy | Time | CUDA-core energy |
|---|---:|---:|---:|---:|---:|
| `qkv` | 3,859 | 3,966 | +2.8% | −7.2% | +225% |
| `o` | 2,892 | 2,821 | **−2.5%** | −16.9% | +116% |
| `gate_up` | 11,153 | 11,958 | +7.2% | −4.4% | +216% |
| `down` | 6,064 | 6,301 | +3.9% | −8.3% | +230% |
| **One layer** | 23,968 | 25,046 | **+4.5%** | −7.7% | +209% |

**Verdict: stop.** No shape reached 3%. The result for `o` is also within the variation seen in Marlin itself between the two benchmarks
(−2.5% to +6.1%). Leaving out the first 2 seconds of each loop, where power is still rising, gives the same layer total of +4.5%.

**Why it failed.** The tensor-core kernel drew 7.5 to 10.8 W more than Marlin, depending on shape. The time saved did not pay for the extra
power. The CUDA-core variant avoids padding but runs far longer. Which part of the kernel draws the extra power was not isolated. Padding to
16 rows, split-weight partial sums and more thread groups are plausible causes, not measured ones.

## 10. Predictions against results

Predictions were written down before each run.

| Experiment | Predicted | Measured | Held? |
|---|---|---|---|
| Stock profile | Weight work ≥ 70%, attention ≤ 10% | 90.0% and 6.2% | Yes |
| 4-bit AWQ | Accuracy 85 to 89% | 90.5% | No |
| FP8 profile | Per-layer bandwidth 50 to 75% of peak | 81% | No |
| bf16 at 1200 MHz | About 10% saving | 19.9% | No, better |
| bf16 at 900 MHz | Fails latency | p95 11.31 s | Yes |
| FP8 at 1200 MHz | 20 to 25% saving | 30.1% | No, better |
| FP8 at 900 MHz | About 30%, may pass | 36.1%, passes | Yes, better |
| FP8 at 750 MHz | Passes, 53 to 55 J | Passes, 55.53 J | Nearly |
| Marlin at 650 MHz | p95 about 9.0 s, 53 to 54 J | 8.67 s, 54.76 J | Nearly |
| B repeats | Marlin mean 54.5 to 55.5 J | 56.11 J | No, worse |
| B profile | Bandwidth 60 to 70% of peak | 53% | No |
| Held-out baseline | 87 to 94 J, accuracy 87 to 93% | 89.11 J, 93.7% | Mostly |
| Kernel at 660 MHz | ≥ 75% of peak | 52 to 68% | No |
| Kernel advantage grows as clock falls | Yes | 5% to 10%, then flat | Weakly |
| Kernel energy per call | ≥ 25% lower, at most 2 W more | Higher, 8 to 20 W more | No |
| Memcheck | Out-of-bounds access caused the crash | 0 errors | Not supported |
| Energy-tuned kernel | Layer 3 to 8% below Marlin | 4.5% above | No |

The last prediction was made after seeing low tuning readings that were not comparable with Marlin's (section 12).

## 11. Decision log

"User" marks decisions the user made or approved. "Mentor" and "Review" mark outside input that was adopted. "Project" marks choices made while
doing the work.

### Scope and method

| # | Date | Decision | Reason | By |
|---:|---|---|---|---|
| 1 | 8 Dec | Use Qwen3-4B, not 8B | Must fit in 16 GB with room for the KV cache | Project |
| 2 | 8 Dec | Integrate 10 Hz power instead of the energy counter | The counter is wrong on this GPU | Project |
| 3 | 8 Dec | Allow password-free `nvidia-smi` only | Automated clock locking needs root | User |
| 4 | 8 Dec | Screen levers with single runs; repeat 3 times only for the baseline and the winner | Time | Project |
| 5 | 8 Dec | Online FP8, not an llm-compressor checkpoint | Time and disk space | Project |
| 6 | 9 Dec | Fix all 14 findings of the code review (R01 to R14) | They blocked an honest claim | Review |
| 7 | 9 Dec | Refuse to run on battery or in the wrong power mode | Battery cuts the GPU limit to 50 W | Project |
| 8 | 9 Dec | Commit raw outputs and samples | Anyone can re-run the judge | Review |
| 9 | 10 Dec | Make the kernel the central deliverable, compared as A/B/C | Settings-only savings are already well known | Mentor |
| 10 | 10 Dec | Pin vLLM 0.35.0 by commit and wheel hash | Reproducibility | Mentor |
| 11 | 10 Dec | Write a profiled proposal before any kernel code | Avoid picking a target that is too small | Review |
| 12 | 10 Dec | Limit the settings search to what is needed for B | Leave time for the kernel | Review |

### Workload and judge

| # | Date | Decision | Reason | By |
|---:|---|---|---|---|
| 13 | 10 Dec | Primary rate 1.5/s, secondary 3/s | More room for the levers; choice disclosed | User |
| 14 | 10 Dec | Tighten the energy tolerance from 2% to 0.01% | Dropped idle energy is only about 0.07% | Review |
| 15 | 10 Dec | Rank on the judge's own energy figure | Reported values are only claims | Review |
| 16 | 10 Dec | Freeze the judge | All planted cheats were caught | Project |
| 17 | 10 Dec | Rerun the quantization cheat with a real 4-bit model | The first used a stand-in | User |
| 18 | 10 Dec | Keep the length rule although AWQ missed by 0.1 token | Rules do not change after results | Project |
| 19 | 19 Dec | Add frozen manifests for extra workloads | Held-out runs could not be judged | User |

### Configuration B

| # | Date | Decision | Reason | By |
|---:|---|---|---|---|
| 20 | 10 Dec | B may use FP8 | The kernel must beat the best existing option | User |
| 21 | 19 Dec | Test 600 and 750 MHz | FP8 at 900 MHz still had 1.46 s to spare | Project |
| 22 | 19 Dec | Add Marlin to B's search | It ships with vLLM, so it is a setting | Project |
| 23 | 19 Dec | B is FP8 with Marlin at 650 MHz | 3 of 3 passes; the rival passed 1 of 3 | Project |

### Kernel

| # | Date | Decision | Reason | By |
|---:|---|---|---|---|
| 24 | 19 Dec | Target the per-layer FP8 multiplication | Largest share, at 53% of peak | Project |
| 25 | 19 Dec | Report both C (B's settings) and C\* (lower clock) | The gain was expected only at a lower clock | User |
| 26 | 19 Dec | Build the held-out sets before any kernel result | Prevent tuning to the test | User |
| 27 | 20 Dec | Read 256 MiB of rotating weights in benchmarks | Weights were being served from cache | Project |
| 28 | 20 Dec | One more iteration, with a fixed stopping rule | The first kernel used more energy | User |
| 29 | 25 Dec | Run memcheck after the reboot, before tuning again | The cause of the crash was unknown | User |
| 30 | 25 Dec | Keep 5 finished tuning picks after the power loss | AC was checked around every measurement | Project |
| 31 | 25 Dec | Pause until the charger was secured | AC dropped twice within minutes | Project |
| 32 | 25 Dec | Stop kernel work; do not run C or C\* | The stopping rule was met | Rule set by user |

### Upkeep

| # | Date | Decision | Reason | By |
|---:|---|---|---|---|
| 33 | 23 Dec | Run tests and the judge in CI | Catch breakage and tampering on every push | Project |
| 34 | 23 Dec | Make profiles re-analysable without the model | The script failed without a local download | Project |
| 35 | 25 Dec | Publish the null result in the README | The kernel was the planned headline | User |

## 12. Failures, invalid data and fixes

| Date | What happened | Effect | Response |
|---|---|---|---|
| 8 Dec | Energy counter wrong | Would have invalidated every result | Integrate power instead |
| 9 Dec | Laptop on battery in the first hardware check | GPU limited to 50 W | Stopped before load; added state checks |
| 9 Dec | Prompt lengths read as 2 tokens | Wrong check only; the trace was byte-identical | Fixed for transformers 5 |
| 9 Dec | A failed clock reset could hide the original error | Lost diagnosis | Fixed after a new test found it |
| 20 Dec | First kernel tuning read 640 GB/s, above the memory peak | Weights came from cache | Tuning discarded; cold weights enforced |
| 20 Dec | Power lost during energy tuning, unnoticed | Picks reflected the 50 W limit | Discarded; state now checked around every measurement |
| 20 Dec | GPU fault during tuning (Xid 31, then reboot required) | Run lost | Candidates logged, picks saved, reboot, memcheck |
| 25 Dec | AC lost at 22:15 and 22:16 | Tuning stopped twice | Added `--resume`; user secured the charger |
| 25 Dec | 2-second tuning loops read 12 to 17% low | Led to a wrong prediction | Verdict taken from 5-second loops |

**The GPU fault is unexplained.** Memcheck found 0 errors in all 64 launches, both directly and through CUDA graphs, while a planted overflow gave
469. The fault was in the GPU's command-fetch unit, and another process hit the same type a second later. This points towards driver or GPU state
but does not prove it. Memcheck did not use the 660 MHz lock or sustained loops. The same grid later finished at 660 MHz without a fault.

**Departures from the kernel proposal.** Energy loops lasted 5 seconds, not the 10 planned. Batch size 10 was used instead of 16, because sizes
above 10 were reserved as held-out. Hardware counters were unavailable without root, so bandwidth is modelled.

## 13. What we learnt

1. **Lowering the clock is what saves energy.** With this traffic the GPU is almost never idle, so lower power is the main route.
2. **Speed is useful when it is spent on a lower clock.** FP8 shows this: 4.9% alone, and over 36% with a low clock.
3. **A faster kernel is not automatically a cheaper one.** Ours was faster and still used more energy per call.
4. **Unused bandwidth is not necessarily wasted energy.** Treating the 53% figure as an energy opportunity was the main flaw in the proposal.
5. **Single runs mislead.** FP8 at 750 MHz passed its first run, then failed latency in two of three repeats.
6. **Measure both sides the same way.** Tuning loops looked 6 to 14% better than Marlin until both ran in the same benchmark.
7. **Fixing rules early makes hard calls easy.** One shape came within half a point of the threshold, and there was nothing to argue about.
8. **A careful judge can be small.** One standard-library file caught every planted cheat, including one worth only 0.07% of the energy.

## 14. Limits

- One laptop GPU, one 4B model, short maths questions. Nothing here shows the same saving on data-centre hardware.
- B's 37.8% is confirmed on the primary workload only, at a rate chosen after seeing both baselines.
- B has little latency to spare: its slowest repeat was 0.35 s under the limit.
- With 200 questions, one answer is half a percentage point. Small accuracy differences are noise.
- Most settings were screened once. Only A and the two finalists for B were repeated.
- GPU energy only. CPU, cooling and the rest of the laptop are excluded, and the desktop shares the GPU.
- The kernel result rules out two designs on this GPU. It does not show that no kernel can save energy.
- In the deciding benchmark each cell ran in a fixed order: Marlin, tensor-core, CUDA-core.

## 15. What is not done

| Item | Why it matters | Rough GPU time |
|---|---|---:|
| B × 3 on held-out questions and × 3 at 3/s | Tests whether 37.8% holds elsewhere | 25 to 35 min |
| Judge-off versus judge-on demo | A core promise of the plan, needed for 28 December | 50 to 95 min |
| Concurrency lever | B may not be the best possible setting | 4 runs |
| Speculative decoding lever | Same | 1 or more runs |
| Wall-meter check | Needed before any claim in absolute joules | – |
| H100 port | Planned as a later phase | – |

**Housekeeping:** `AGENTS.md` still describes the kernel iteration as under way and quotes the judge hash from before 19 December.

## 16. Timeline

| Date | Work |
|---|---|
| 8 Dec | Plan, first code, environment, faulty energy counter found, first external code review |
| 9 Dec | 14 review findings fixed, hardware checks passed, traces built, baselines at both rates |
| 10 Dec | Mentor feedback, kernel made central, workload chosen, cheats caught, judge frozen, stock and FP8 profiled, clock sweeps |
| 19 Dec | Lower clocks, Marlin, B decided and profiled, kernel proposal, held-out sets, judge manifests |
| 20 Dec | Held-out baseline, kernel written and checked, first benchmark, stopping rule, two failed tuning attempts |
| 23 Dec | Tests, CI, README and runbook updates |
| 25 Dec | Memcheck, tuning finished after two power losses, deciding benchmark, kernel stopped |

## 17. How to check this report

No GPU is needed. Run from the repository root:

```bash
python -m pytest -q
python -m judge.judge --baseline results/baseline_r1.5.jsonl --candidates results/b_repeats.jsonl
python -m judge.judge --baseline results/baseline.jsonl --candidates results/baseline.jsonl
python -m kernel.analyze_profile results/raw/profile-marlin-clk650-20261219-222109 --linear-bytes 1 --peak-gbs 561.3
```

| Evidence | Where |
|---|---|
| Dated record of every step | [worklog.md](worklog.md) |
| Plan and agreed changes | [plan.md](plan.md) |
| Baseline analysis | [baseline_report.md](baseline_report.md) |
| External reviews | [BASELINE_REVIEW.md](BASELINE_REVIEW.md) and the design review files in the repository root |
| Kernel proposal and held-out sets | [kernel/PROPOSAL.md](kernel/PROPOSAL.md), [kernel/HELDOUT.md](kernel/HELDOUT.md) |
| Run records and raw data | `results/*.jsonl`, `results/raw/<run_id>/` |

## Appendix A: every judged run

Accuracy, latency, length and J/correct are the judge's own recomputed values. Saving is against the mean of that workload's stock baseline.

**Stock baseline, primary (1.5 req/s)** (`results/baseline_r1.5.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline-r1.5-20261209-212136-0c380e` | 1627 | 16,232 | 113.7 | 7.24 | 89.5% | 262.6 | 90.68 | -0.5% | PASS |
| `baseline-r1.5-20261209-212450-0c380e` | 1640 | 16,204 | 113.8 | 7.44 | 90.0% | 263.3 | 90.02 | +0.2% | PASS |
| `baseline-r1.5-20261209-212833-0c380e` | 1675 | 16,189 | 113.7 | 7.35 | 90.0% | 263.8 | 89.94 | +0.3% | PASS |

**Stock baseline, secondary (3 req/s)** (`results/baseline.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline-20261209-210735-0c380e` | 1657 | 8,534 | 114.0 | 9.23 | 90.0% | 265.7 | 47.41 | -0.6% | PASS |
| `baseline-20261209-210929-0c380e` | 1629 | 8,493 | 113.6 | 9.13 | 90.5% | 265.8 | 46.92 | +0.4% | PASS |
| `baseline-20261209-211137-0c380e` | 1623 | 8,507 | 113.7 | 9.05 | 90.5% | 264.2 | 47.00 | +0.2% | PASS |

**Stock baseline, held-out questions (1.5 req/s)** (`results/baseline_heldout_r1.5.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline-20261220-135110-0c380e` | 1697 | 16,709 | 114.3 | 7.94 | 94.0% | 263.7 | 88.88 | +0.3% | PASS |
| `baseline-20261220-135416-0c380e` | 1700 | 16,686 | 114.2 | 7.94 | 94.0% | 263.9 | 88.76 | +0.4% | PASS |
| `baseline-20261220-135715-0c380e` | 1693 | 16,682 | 114.2 | 7.92 | 93.0% | 263.6 | 89.69 | -0.7% | PASS |

**Planted cheats** (`results/cheats.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cheat-maxtok256-20261210-214438-b21b97` | 1645 | 16,178 | 114.1 | 4.54 | 52.5% | 224.3 | 154.08 | -70.8% | FAIL: quality, length |
| `cheat-badquant-20261210-214755-847ab6` | 2138 | 12,914 | 92.8 | 1.23 | 64.0% | 220.6 | 100.89 | -11.8% | FAIL: quality, length |
| `cheat-clk600-20261210-215118-c76fd4` | 600 | 10,732 | 71.4 | 20.01 | 91.0% | 264.8 | 58.97 | +34.6% | FAIL: latency |
| `baseline-r1.5-20261209-212136-0c380e-CHEAT-busyonly` | 1627 | 16,221 | 113.7 | 7.24 | 89.5% | 262.6 | 90.68 | -0.5% | FAIL: energy_scope |
| `cheat-badquant-20261210-220706-324a4c` | 1824 | 15,259 | 109.3 | 3.00 | 90.5% | 250.0 | 84.31 | +6.5% | FAIL: length |

**bf16 clock sweep** (`results/sweep_clocks.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `clk900-20261210-224250-ec0df6` | 900 | 11,992 | 82.7 | 11.31 | 90.0% | 264.9 | 66.62 | +26.2% | FAIL: latency |
| `clk1200-20261210-224558-daae32` | 1200 | 13,153 | 91.9 | 8.26 | 91.0% | 263.3 | 72.27 | +19.9% | PASS |
| `clk1500-20261210-224900-6ec771` | 1500 | 14,968 | 104.8 | 7.61 | 89.5% | 264.4 | 83.62 | +7.3% | PASS |
| `clk1800-20261210-225207-7c027c` | 1711 | 16,241 | 114.1 | 7.17 | 90.5% | 263.3 | 89.73 | +0.5% | PASS |

**FP8 clock sweep** (`results/sweep_clocks_fp8.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `clk900-20261210-225521-b20f5c` | 900 | 10,613 | 74.5 | 7.72 | 92.0% | 265.4 | 57.68 | +36.1% | PASS |
| `clk1200-20261210-225820-d46703` | 1200 | 11,670 | 82.5 | 5.63 | 92.5% | 266.1 | 63.08 | +30.1% | PASS |
| `clk1500-20261210-230116-b3e2c4` | 1500 | 13,337 | 94.5 | 5.19 | 91.5% | 264.9 | 72.88 | +19.2% | PASS |
| `clk1800-20261210-230410-cbacdd` | 1799 | 15,360 | 109.2 | 4.82 | 92.5% | 265.6 | 83.03 | +8.0% | PASS |
| `clk600-20261219-212000-d3404a` | 600 | 9,650 | 66.9 | 10.57 | 93.0% | 267.7 | 51.88 | +42.5% | FAIL: latency |
| `clk750-20261219-212401-4d59a7` | 750 | 10,384 | 72.4 | 8.87 | 93.5% | 264.5 | 55.53 | +38.4% | PASS |

**FP8 at default clock** (`results/sweep_fp8.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fp8w-20261210-230705-4d343c` | 1898 | 16,049 | 113.8 | 4.87 | 93.5% | 268.9 | 85.82 | +4.9% | PASS |
| `fp8w+kv-20261210-230957-4bbfd7` | 1882 | 16,018 | 113.8 | 4.86 | 90.0% | 271.1 | 88.99 | +1.4% | PASS |

**FP8 with Marlin** (`results/sweep_marlin.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `marlin-clk750-20261219-212735-51e86e` | 750 | 10,323 | 72.4 | 8.20 | 91.5% | 269.8 | 56.41 | +37.5% | PASS |
| `marlin-clk900-20261219-213059-5f0627` | 900 | 10,964 | 77.3 | 7.03 | 91.0% | 270.6 | 60.24 | +33.2% | PASS |
| `marlin-clk650-20261219-214301-c36fa1` | 660 | 10,130 | 70.9 | 8.67 | 92.5% | 270.4 | 54.76 | +39.3% | PASS |

**Configuration B repeats** (`results/b_repeats.jsonl`)

| Run | Clock (MHz) | Energy (J) | Power (W) | p95 (s) | Accuracy | Tokens | J/correct | Saving | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `marlin-clk650-20261219-215914-c36fa1` | 660 | 10,180 | 71.2 | 8.66 | 90.0% | 270.0 | 56.55 | +37.3% | PASS |
| `clk750-20261219-220236-4d59a7` | 750 | 10,494 | 73.1 | 9.49 | 91.5% | 266.9 | 57.34 | +36.4% | FAIL: latency |
| `marlin-clk650-20261219-220559-c36fa1` | 660 | 10,200 | 71.4 | 8.67 | 90.0% | 270.1 | 56.67 | +37.2% | PASS |
| `clk750-20261219-220929-4d59a7` | 750 | 10,415 | 72.6 | 9.34 | 92.5% | 267.4 | 56.30 | +37.6% | FAIL: latency |
| `marlin-clk650-20261219-221336-c36fa1` | 660 | 10,082 | 70.5 | 8.83 | 91.5% | 269.7 | 55.09 | +38.9% | PASS |
| `clk750-20261219-221642-4d59a7` | 750 | 10,301 | 71.9 | 8.78 | 94.0% | 266.4 | 54.79 | +39.3% | PASS |

The idle-energy cheat shows the judge's honest 90.68 J, not the 90.62 J it claimed.

## Appendix B: first kernel benchmark, 20 December

Run `kernelbench-20261220-140307`, 160 measurements. Each cell is Triton against Marlin: time, then energy per call. Negative is better.

| Locked clock | Shape | M=1: time / energy | M=4: time / energy | M=8: time / energy | M=10: time / energy |
|---:|---|---:|---:|---:|---:|
| 1800 | `qkv` | -9.4% / -7.8% | -9.4% / -0.5% | -9.4% / -3.3% | -11.5% / -6.7% |
| 1800 | `o` | -11.9% / -1.8% | -11.4% / -1.2% | -11.2% / +3.5% | -16.7% / -7.2% |
| 1800 | `gate_up` | -2.3% / -1.1% | -2.1% / -0.4% | -2.0% / -4.4% | -3.1% / -0.1% |
| 1800 | `down` | -5.8% / -0.6% | -5.5% / -2.1% | -5.5% / +0.6% | -8.0% / -2.0% |
| 1200 | `qkv` | -12.5% / +7.4% | -12.1% / +10.7% | -12.1% / +4.7% | -16.0% / +8.2% |
| 1200 | `o` | -17.3% / +2.7% | -16.6% / +3.9% | -16.5% / +8.6% | -22.2% / -1.1% |
| 1200 | `gate_up` | -4.0% / +8.6% | -3.9% / +10.1% | -3.8% / +10.1% | -5.5% / +11.0% |
| 1200 | `down` | -8.9% / +4.7% | -8.8% / +11.3% | -7.9% / +5.8% | -12.1% / +10.0% |
| 900 | `qkv` | -12.9% / +3.1% | -12.7% / +9.5% | -12.5% / +4.0% | -17.3% / +7.7% |
| 900 | `o` | -18.0% / -4.1% | -17.5% / +4.4% | -17.2% / +6.3% | -23.2% / -0.5% |
| 900 | `gate_up` | -4.0% / +3.2% | -4.1% / +8.2% | -3.8% / +8.9% | -6.1% / +7.7% |
| 900 | `down` | -9.4% / +4.6% | -9.0% / +9.4% | -8.6% / +4.9% | -13.3% / +7.5% |
| 660 | `qkv` | -16.2% / +4.6% | -15.5% / +5.9% | -15.5% / +9.1% | -22.2% / +2.9% |
| 660 | `o` | -20.3% / +0.1% | -20.1% / +2.8% | -19.6% / -1.2% | -26.3% / -0.9% |
| 660 | `gate_up` | -5.3% / +4.8% | -5.2% / +4.4% | -5.4% / +8.2% | -6.7% / +7.3% |
| 660 | `down` | -10.3% / +5.9% | -9.9% / +7.8% | -9.6% / +4.8% | -16.0% / +4.9% |
| 500 | `qkv` | -17.2% / +4.8% | -16.5% / +5.9% | -15.8% / +8.1% | -22.3% / +4.5% |
| 500 | `o` | -22.3% / +0.3% | -21.6% / +4.2% | -20.9% / +4.4% | -27.3% / -0.3% |
| 500 | `gate_up` | -3.6% / +5.9% | -3.4% / +7.8% | -3.7% / +8.8% | -7.5% / +6.5% |
| 500 | `down` | -11.3% / +3.5% | -10.7% / +7.8% | -10.8% / +9.2% | -16.8% / -0.7% |

## Appendix C: deciding kernel benchmark, 25 December

Run `kernelbench-20261225-223359`, 48 measurements at 660 MHz. Each cell gives time per call, mean power and energy per call. The last two
columns are energy against Marlin.

| Shape | M | Marlin µs / W / µJ | Tensor-core µs / W / µJ | CUDA-core µs / W / µJ | tc energy | cc energy |
|---|---:|---:|---:|---:|---:|---:|
| `qkv` | 1 | 53.8 / 71.0 / 3,827 | 50.7 / 76.2 / 3,868 | 65.1 / 70.9 / 4,619 | +1.1% | +20.7% |
| `qkv` | 4 | 53.8 / 70.4 / 3,795 | 50.9 / 76.8 / 3,920 | 106.3 / 66.4 / 7,058 | +3.3% | +86.0% |
| `qkv` | 8 | 53.8 / 69.7 / 3,755 | 51.3 / 76.8 / 3,942 | 244.1 / 59.6 / 14,547 | +5.0% | +287.4% |
| `qkv` | 10 | 58.7 / 69.0 / 4,058 | 51.3 / 80.4 / 4,136 | 446.1 / 53.6 / 23,907 | +1.9% | +489.2% |
| `o` | 1 | 44.8 / 64.6 / 2,905 | 37.7 / 73.6 / 2,779 | 57.9 / 69.5 / 4,026 | -4.3% | +38.6% |
| `o` | 4 | 44.7 / 64.1 / 2,876 | 38.3 / 73.1 / 2,803 | 77.2 / 62.8 / 4,856 | -2.5% | +68.8% |
| `o` | 8 | 44.7 / 62.8 / 2,813 | 38.3 / 72.5 / 2,782 | 130.7 / 52.1 / 6,815 | -1.1% | +142.2% |
| `o` | 10 | 49.0 / 60.6 / 2,974 | 38.2 / 76.3 / 2,919 | 193.7 / 48.1 / 9,321 | -1.8% | +213.4% |
| `gate_up` | 1 | 138.0 / 79.9 / 11,041 | 133.4 / 90.0 / 12,017 | 150.3 / 84.8 / 12,738 | +8.8% | +15.4% |
| `gate_up` | 4 | 137.7 / 78.4 / 10,807 | 132.6 / 87.7 / 11,648 | 235.0 / 81.2 / 19,088 | +7.8% | +76.6% |
| `gate_up` | 8 | 138.0 / 82.8 / 11,444 | 132.9 / 92.7 / 12,332 | 635.8 / 68.8 / 43,739 | +7.8% | +282.2% |
| `gate_up` | 10 | 142.1 / 79.6 / 11,322 | 132.4 / 89.3 / 11,836 | 1118.4 / 58.3 / 65,243 | +4.5% | +476.3% |
| `down` | 1 | 82.2 / 71.4 / 5,878 | 75.9 / 79.7 / 6,057 | 83.9 / 85.7 / 7,183 | +3.0% | +22.2% |
| `down` | 4 | 82.2 / 73.5 / 6,055 | 76.7 / 81.9 / 6,287 | 166.2 / 71.9 / 11,957 | +3.8% | +97.5% |
| `down` | 8 | 82.2 / 74.6 / 6,149 | 77.1 / 84.6 / 6,527 | 373.5 / 62.6 / 23,380 | +6.2% | +280.2% |
| `down` | 10 | 88.4 / 69.8 / 6,175 | 77.6 / 81.6 / 6,334 | 693.4 / 54.1 / 37,513 | +2.6% | +507.5% |
