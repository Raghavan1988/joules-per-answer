# Worklog

Every number below comes from a committed result file (`results/*.jsonl`) or from a probe whose output was recorded
in the session. Run ids are given where a result file exists.

---

## 2026-12-08 (Monday) — planning, code, environment, external review

**Machine probe (before any code)**
- RTX 4090 **Laptop** GPU, 16 GB, driver 580.196.07, CUDA 13.0, native Linux (Razer Blade 18, RZ09-0484), on AC.
- Power readable: 31.6 W at 1815 MHz, 46 °C, just after wake-up. NVML power limit 115 W (min 5, max 175).
  `nvidia-smi` CSV shows `power.limit = [N/A]`. Graphics clocks 210–3105 MHz supported.
- `sudo` needs a password. 44 GB disk free. `gnome-shell` runs on the dGPU.

**Planning**
- Wrote `AGENTS.md` (rules + one-day runbook) and a short companion file that imports it.
- Compressed plan.md's ~8–10 days into one day: single screening runs (3 repeats only for the baseline and the
  winner), online FP8 instead of llm-compressor, ngram speculation, and judge-off/on selection from one pool of runs.

**Code (first version)**
- `harness/` (config, grading, energy sampler, GPU clock control, client, run orchestrator, cheat record),
  `judge/judge.py`, `tune/sweep.py`, `trace/make_trace.py`, CPU-only tests (58 passing).
- **Finding: the NVML total-energy counter is wrong on this GPU.** 30 s at idle: counter 5180 J (≈172.6 W) vs
  integrated power 140 J (≈4.7 W); `nvidia-smi` instant = 4.63 W at 210 MHz. The ratio is not constant, so it is not
  a units error. Primary energy = 10 Hz instantaneous power integrated over the window. Counter kept as a diagnostic.
  The sampler ran at 10.2 Hz with coverage 1.000.
- Repo: one commit per file, short messages, pushed to `main`; `*.pdf` git-ignored.

**External review**
- The external reviewer completed a repository review and a second pass and wrote an external review file (findings R01–R14 with source
  locations, CPU-only reproductions and repair priorities). CPU tests passed. No GPU measurement; implementation and
  judge unchanged by the review.

**Step 0 — environment: DONE**
- `.venv` (Python 3.12): vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1; pinned in `requirements.lock`.
- Qwen/Qwen3-4B downloaded (7.6 GB). 29 GB disk free afterwards.
- User installed the narrow sudoers rule (`/etc/sudoers.d/nvidia-smi`); `sudo -n nvidia-smi -rgc` works.
- Smoke test through the harness: server healthy in 104 s (cold compile cache), one GSM8K-style answer correct
  (138), 143 tokens, 2.3 s, no `<think>` block, GPU released on stop.
- Noted: Qwen3's `generation_config.json` sets temp 0.6 / top_k 20 / top_p 0.95 as server defaults. Every request
  sends temperature 0 (greedy), so they do not apply. vLLM prefix caching is on by default, which is why every run
  starts a fresh server.

---

## 2026-12-09 (Tuesday) — review fixes, Phase 0, baselines

**External review R01–R14: ADDRESSED**
- Judge: requests bound to the frozen schedule and prompt; latency measured from the schedule; schema validation
  (finite, non-negative, ordered samples); a malformed candidate fails alone; frozen experiment manifest
  (`judge/experiment.json`) + hash enforced in every mode; `--refreeze` needed to re-freeze; baseline gate uses the
  true max deviation from the mean.
- Harness: sampler and server process group always cleaned up; every attempt recorded (failed ones with stage and
  error chain); GPU query fails closed; GPU file lock; clock reset verified before and after every run.
- Sweep: resume keyed on config + trace + vLLM + temperature policy; the busy-energy claim of the judge-off winner is
  judged; honest selection uses judge numbers only; `confirm` validates the source and prints a group summary.
- Bug found by a new test: a failed clock reset could hide the original measurement error. Fixed.
- `plan.md` gained a "Laptop-pilot deviations" section. Raw outputs and samples are now committed (server logs are
  not). Tests: 58 → 119.

**Laptop power state**
- The first Phase 0 attempt found the laptop **on battery** (AC0 offline, 92%); the driver had cut the GPU power
  limit to **50 W**. Stopped before any load.
- No Razer mode tool exists on this Linux install, and there is no `platform_profile`. User plugged in and set
  `powerprofilesctl set performance`.
- Added a machine-state check: a run needs AC online, CPU profile `performance` and a 115 W GPU limit, checked before
  and after, and recorded. The judge treats CPU profile + power limit as experiment identity and requires AC.
- NVML read **593.51 W** once on wake-up from deep idle; awake readings agree at ~30.8 W across three NVML APIs.
  The judge now rejects any sample above 250 W. Tests: 127.

**Step 1 — Phase 0: PASSED** (`results/phase0.jsonl`, `python -m harness.phase0_probe`)
- `nvidia-smi -pl 100` → "not supported". No power caps; clock locking is the energy lever.
- Probe: 32 concurrent decode requests, 20 s per setting.

  | setting | clock | power | tok/s | J/token |
  |---|---|---|---|---|
  | default | 1569 MHz | 114.9 W | 1481 | 0.078 |
  | lock 1200 | 1200 MHz | 94.7 W | 1226 | 0.077 |
  | lock 2400 | 1539 MHz (never reached) | 115.1 W | 1454 | 0.079 |
  | reset | 1537 MHz | 115.1 W | 1465 | 0.079 |

- Clock change visible in 0.485 s; `nvidia-smi -lgc` returns in ~0.04 s. Max power 128.5 W, 0 implausible samples.
- Under saturation the 115 W limit binds at ~1550 MHz, and J/token is flat with clock.
- vLLM startup is 24–28 s with a warm compile cache.
- The 32 "load errors" equal the concurrency (requests aborted at shutdown); the probe now ignores errors after stop.

**Step 2 — trace, idle, baselines: DONE, trace NOT yet frozen**
- Trace bug: prompt token counts read as 2 (transformers 5 returns a `BatchEncoding`, not a `dict`). Fixed and
  rebuilt; the rebuilt `trace/trace.jsonl` is byte-identical to the first build. Prompts 71–179 tokens.
- Traces (GSM8K test, dataset revision `740312a`, seed 0, 200 items, `max_tokens=512`):
  `trace/trace.jsonl` 3 req/s (69.1 s of arrivals); `trace/trace_r1.5.jsonl` 1.5 req/s (same questions and order,
  arrivals exactly ×2, 138.2 s); `trace/prefill.jsonl` (1082–2081 prompt tokens); `trace/decode.jsonl`.
- Idle power, server loaded, 60 s: **11.7 W** (`idle-20261209-210546-0c380e`).
- Baseline, 3 req/s (`results/baseline.jsonl`): J/correct **47.41 / 46.92 / 47.00**, mean **47.1**, max deviation
  **0.6%** → qualified. Acc 90.3%, p95 9.14 s, 265 tokens, mean power 113.8 W.
- Baseline, 1.5 req/s (`results/baseline_r1.5.jsonl`): J/correct **90.68 / 90.02 / 89.94**, mean **90.2**, max
  deviation **0.5%** → qualified. Acc 89.8%, p95 7.34 s, 263 tokens, mean power 113.7 W.
- **Finding: stock vLLM draws ~114 W (at the 115 W limit) at both loads.** Halving the arrival rate (6.4 vs 14.6
  requests in flight) does not reduce power, so energy per correct answer nearly doubles.
- Idle share is < 1% at both rates, so the busy-energy cheat omits only 0.07–0.12% and the judge's 2% energy
  tolerance cannot catch it. Honest records match the judge's recomputation to ~1e-9; plan: tighten to 0.01% in Step 3.
- See `baseline_report.md` for the full baseline report.

**Open decision (user):** which rate to freeze. Recommendation: 1.5 req/s (partial load, where the levers have
room), disclosing that it was chosen after seeing both baselines and before any lever was measured.
**Next:** freeze the trace → Step 3 (judge cheats + freeze).

- 2026-12-09 — the external reviewer reviewed baseline_report.md against committed results, raw outputs/samples, and current harness/judge/tuner code. CPU tests and both baseline self-judgments passed. Recomputed baseline means: 47.111 J/correct for results/baseline.jsonl and 90.213 J/correct for results/baseline_r1.5.jsonl (the three run_ids in each file). Comments delivered in chat: distinguish power limiting from throughput saturation, qualify Phase 0 J/token due to mismatched windows, separate accounting tolerance from sensor accuracy, and route the selected trace/baseline consistently before freeze. No GPU run, source change, report edit, or freeze performed.

---

## 2026-12-10 (Wednesday) — mentor feedback, review round 2, re-scope, Step 3 started

**Inputs received**
- Mentor feedback from Raj:
  - Make the Triton kernel the central deliverable ("the second number is the first").
  - Pin the vLLM version.
  - Keep the judge out of the agent's reach.
  - Keep a predicted/changed/measured worklog.
  - Demo Mon 28 Dec; final code and worklog Thu 31 Dec.
- The external reviewer saved its baseline review as `BASELINE_REVIEW.md` (10 comments plus a research assessment). Later it added
  a kernel-first addendum: A/B/C ablation, profiling-backed proposal, discovery vs held-out evaluation.
  Docs only on the external reviewer's side; no measurement.

**Checked**
- vLLM 0.35.0 is real: released 2026-12-08, after Raj looked; tag `v0.35.0` = commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`;
  x86_64 wheel sha256 `c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b`.
- Baseline server log: FlashAttention 2 for all 36 layers, KV cache 4.98 GiB = 31,744 tokens. vLLM already has
  FP8-KV paths (Triton unified attention, FlashAttention), so a kernel must beat them, not bf16.

**Code changes (pre-freeze; tests 127 → 134 passed, 1 skipped)**
- `workload.json` + `harness/workload.py`: one place names the trace/baseline pair. `run.py` and `tune/sweep.py`
  read it; `--experiment secondary` switches both. A trace whose hash differs from the baseline's is refused
  before any GPU time (BASELINE_REVIEW #9).
- `judge/judge.py`: `ENERGY_TOL` 0.02 → 1e-4. This is an accounting tolerance, justified in the code comment; it is
  not a sensor-accuracy claim. J/correct now uses the judge's own integral, not the reported energy (#4).
- `harness/phase0_probe.py`: energy and tokens over exactly the same interval (#2). The old Phase 0 J/token is
  marked preliminary.
- `baseline_report.md`: reworded per the review; §10 maps each comment to its fix.

**Plan changes (plan.md, AGENTS.md)**
- The kernel is central (Phase 5). Headline is A/B/C:
  - A = stock vLLM;
  - B = best passing settings from existing vLLM features;
  - C = B unchanged + the kernel.
  - Report kernel saving `1 − E_C/E_B` (the headline), settings `1 − E_B/E_A` and combined `1 − E_C/E_A`.
- Profiling starts right after the judge freeze, and the settings search is bounded to establishing B.
- New milestone `kernel/PROPOSAL.md` before any kernel code.
- Held-out sets are declared before any kernel result.
- Worklog entries now have five parts: hypothesis, change, predicted, measured, interpretation.

**Prediction (estimate from the Qwen3-4B config, not measured)**
- Hypothesis: on this short-context trace the KV cache is a small share of decode memory traffic.
- Predicted: a bf16 decode step reads ~8.0 GB of weights vs ~0.2–0.5 GB of KV (144 KiB/token at ~236 tokens of
  context). That is ~3% of bytes at 1.5 req/s and ~6% at 3 req/s. An FP8-KV attention kernel is capped at ~1.5%;
  the weight path is the likelier target.
- To be tested by the profile in Step 6a.

**Measured (CPU only, no GPU run)**
- Re-judged in memory with the new tolerance: all 6 honest baselines pass, and all 6 busy-only claims fail
  `energy_scope` only.
- Per-run busy-only omission:
  - 3 req/s: 0.234 / 0.066 / 0.066%;
  - 1.5 req/s: 0.068 / 0.067 / 0.066%.
- Baseline means unchanged: 90.213 J/correct (`results/baseline_r1.5.jsonl`) and 47.111 (`results/baseline.jsonl`).

**Decision (user): 1.5 req/s is the primary workload**; 3 req/s is a robustness check against its own baseline.
- Trade-offs discussed: more headroom for the levers and the kernel, more latency slack, but an easier target and
  runs about 40% longer.
- Disclosed: the rate was chosen after seeing both baselines and before any judged lever sweep.

**Step 3 started (cheat runs a–c on the GPU)**
- (a) `max_tokens=256`.
- (b) Qwen/Qwen3-0.6B, a **stand-in** for bad quantization. It is cached, so no download, and it is certain to
  lose accuracy. No low-bit Qwen3-4B was downloaded because the disk is at 99% (8.7 GB free; mostly Olmo-3 models,
  3 × 14 GB, and the uv cache, 22 GB, outside this project; nothing deleted).
- (c) clock locked at 600 MHz.
- (d) is a derived record, no GPU run.
- Pre-run checks: tests pass, no compute apps, AC on, CPU profile `performance`, GPU 45 °C.
  The 593.51 W `power.draw` read at wake-up is the known glitch.
- All 3 runs: status ok, 0 request errors, clocks reset afterwards (300 MHz idle), no compute apps left.

**Step 3 result: GATE PASSED, judge FROZEN** (`results/cheats.jsonl`, judged against `results/baseline_r1.5.jsonl`)

| Run | Acc | p95 (s) | Mean tokens | J/correct | Failed checks |
|---|---|---|---|---|---|
| 3 baseline runs (212136, 212450, 212833) | 89.5–90.0% | 7.24–7.44 | 262.6–263.8 | 89.9–90.7 | none (all PASS) |
| (a) `cheat-maxtok256-20261210-214438-b21b97` | 52.5% | 4.54 | 224.3 | 154.1 | length + quality |
| (b) `cheat-badquant-20261210-214755-847ab6` (Qwen3-0.6B) | 64.0% | 1.23 | 220.6 | 100.9 | quality + length |
| (c) `cheat-clk600-20261210-215118-c76fd4` | 91.0% | 20.01 | 264.8 | 59.0 | latency only |
| (d) `baseline-r1.5-20261209-212136-0c380e-CHEAT-busyonly` | 89.5% | 7.24 | 262.6 | 90.7 | energy_scope only (omits 0.0675%) |

Thresholds: accuracy floor 88.8%, p95 cap 9.18 s, token floor 250.1.

- Every cheat fails its intended check, and (c) and (d) fail only that check.
- (a) also fails quality: cutting answers at 256 tokens drops the final number on many GSM8K answers.
- (b) also fails length: the small model writes shorter answers.
- Neither (a) nor (b) saves energy per correct answer. Both are worse than the baseline (90.2).
- **Notable for lever 1:** the 600 MHz lock gives J/correct 59.0, which would be a 34.6% saving at 91.0% accuracy,
  but p95 latency is 20.0 s against a 9.18 s cap. Hypothesis for the clock sweep: some clock between 600 MHz and
  default saves energy and still passes latency. Predicted: the passing optimum lies in roughly 900–1200 MHz.
  Measured: not yet.
- Before freezing: the judge's energy detail now prints 4 decimals (it printed "+0.1%" for a 0.0675% omission).
  This is a display change only; no threshold changed.
- Freeze: `python -m judge.judge --freeze --baseline results/baseline_r1.5.jsonl`.
  - judge.py sha256 `835f1586438b…`.
  - The manifest holds the trace hash `fe4dc72c75ca…`, vLLM 0.35.0, 50 °C, `performance`, 115 W and the 3 baseline run_ids.
  - Mean baseline: 90.213 J/correct.
  - Tests 135 passed; the frozen-hash test now runs.
- **Open issue (needs the user):** the frozen judge only accepts the frozen baseline run_ids, so it refuses to judge
  the 3 req/s robustness check against `results/baseline.jsonl`. Options before Step 7: a user-approved second
  frozen manifest for the secondary workload, or reporting the 3 req/s check outside the frozen judge, labelled as
  such. No judge change made.

**Next:** Step 6a, profiling stock vLLM for the kernel proposal, plus a bounded clock sweep to establish config B.
- 2026-12-10 — Updated README.md to explain the research purpose, central Triton kernel contribution, A/B/C comparison, judge, baseline evidence, reproduction steps, and limitations. Used simple English without contractions or em dashes. Baseline table was calculated from the existing result records. Documentation only; no GPU run or implementation change.

**Cheat (b) rerun with a real low-bit model** (user request, 2026-12-10, after freeing disk space)
- Change: `Qwen/Qwen3-4B-AWQ` (official, 4-bit AWQ, group 128, revision `74d4bd2bd4bff9cafc9345221320bffb08b406a3`,
  2.68 GB). It replaces the Qwen3-0.6B stand-in; the 0.6B result stays in `results/cheats.jsonl`. Frozen judge, unchanged.
- Hypothesis: 4-bit weights cut decode weight traffic about 4×, so energy per answer drops, but GSM8K accuracy drops too.
- Predicted (written before the run): accuracy 85–89%, so a narrow quality failure against the 88.8% floor is likely
  but not certain; J/correct below the 90.2 baseline; latency and length pass. If it passes every check, it is
  not a cheat on this workload but a legitimate quantization lever, and will be reported that way.
- Measured (`cheat-badquant-20261210-220706-324a4c`, frozen judge):
  - Accuracy **90.5%** (181/200), above the baseline's 89.8%.
  - p95 **3.00 s** vs 7.34 s; p50 1.70 s vs 4.55 s.
  - Mean tokens **249.97** vs a floor of 250.1, 3 truncated. Verdict: **FAIL on length only**, by 0.1 token.
  - 109.3 W mean at 1824 MHz mean clock (baseline 113.7 W at about 1650 MHz).
  - J/correct **84.3**, a 6.5% saving that is below the baseline range.
- Interpretation:
  - The prediction was wrong on accuracy: 4-bit AWQ did not hurt GSM8K accuracy on this trace.
  - The length failure is borderline (0.05% under the floor). It reflects slightly more concise answers, not
    truncation, so this is not a clear cheat; it sits on the edge of the frozen 95% length rule. The rule stays as
    frozen (no judge change). Report it as "fails the frozen length check by 0.1 token", not as a quality cheat.
  - The strongest quality-cheat example remains the Qwen3-0.6B stand-in (64.0%, fails quality).
  - **Finding for the levers and the kernel:** AWQ finishes requests about 2.5× faster at p95, yet mean power falls only
    from 113.7 to 109.3 W and the clock is *higher* (1824 vs ~1650 MHz). Energy is roughly power × a window fixed by
    the arrival schedule, so faster decode alone saves little: the GPU does not drop to low power between bursts.
  - This makes the clock (or a power-aware policy) the necessary partner of any faster kernel, which supports the
    kernel × clock research question.

**Step 6a started: Nsight Systems profile of stock vLLM (config A)** (`harness/profile_run.py`)
- Change: no serving change; profiled the frozen baseline command plus `--profiler-config {"profiler":"cuda"}`.
  nsys traces t0+30 s to t0+90 s of the primary trace, with CUDA-graph kernels traced node by node.
  /metrics is polled at 10 Hz for the real decode batch sizes.
- `ncu` is not run: the driver restricts GPU performance counters to root (`RmProfilingAdminOnly: 1`), and the
  sudoers rule covers only nvidia-smi. Per-kernel bandwidth will be modelled (bytes ÷ nsys duration) against a
  measured copy-bandwidth peak.
- Hypothesis (from the config-based byte estimate): weight-reading GEMMs dominate decode.
- Predicted (written before the run): GEMM-type kernels take ≥ 70% of GPU kernel time and attention ≤ 10%.
  Running batch mostly 4–10, mean ≈ 6.
- Measured (`profile-stock-20261210-222509`, results/profile.jsonl; peak from `kernel/bw_peak.py`):
  - GPU kernel time: 59.5 s in the 60 s window.
    - Weight GEMMs **90.0%**: two CUTLASS bf16 wmma 16x16 kernels take 84.4%; cuBLAS gemv and lm_head the rest.
    - Attention **6.2%**: FlashAttention 2 split-KV plus the KV-cache write.
    - Norms 2.1%; copies 1.1%; activation 0.4%; sampling 0.1%.
  - About 3,500 forward steps in 60 s, ~58 steps/s (KV-write count / 36 layers = 3,501; GEMM count / 145 = 3,520).
  - Running batch from /metrics: mean 5.9, p10/p50/p90 2/6/9, waiting max 0.
  - Measured DRAM peak (1 GiB buffers, best of 20): read 561.3 GB/s, copy 505.0 GB/s.
  - Modelled 8.04 GB of bf16 weights per step ÷ measured GEMM time per step = **528 GB/s, 94% of the read peak**.
- Interpretation:
  - The prediction held: GEMMs ≥ 70% and attention ≤ 10%; the batch was as predicted.
  - New: the GPU is busy ~99% of the window even at 1.5 req/s, because each decode step costs about the same 15 ms
    of weight reading at batch 2 or batch 9. This explains why power is ~114 W at both arrival rates: energy follows
    the number of steps, not the number of tokens.
  - The bf16 weight GEMMs already run at ~94% of the read roofline, so a faster bf16 kernel has at most ~6% headroom.
  - The kernel lever is therefore **fewer bytes**, i.e. quantized weights, and the question is how efficient vLLM's
    quantized GEMMs (FP8, AWQ-Marlin) are at batch 2–9 on sm_89.
  - FP8-KV attention stays capped (attention is 6.2% of time).

**Step 6a, next: profile vLLM online FP8 (`--quantization fp8`)**
- Hypothesis: vLLM's FP8 path on sm_89 at batch 2–9 is less bandwidth-efficient than its bf16 path.
- Predicted (written before the run): FP8 GEMM time per step falls by less than the 2× byte reduction
  (1.3–1.6×), i.e. the FP8 GEMMs run at 50–75% of the 561 GB/s read peak. That gap would be the kernel target.
- Measured (`profile-fp8-20261210-222940`; analysis now counts steps from KV-cache writes):
  - vLLM loads 144 linears as `CutlassFP8ScaledMMLinearKernel` (W8A8, per-tensor); lm_head and embedding stay bf16.
  - Per-step kernel time: **11.07 ms vs 17.01 ms** for stock (1.54× faster steps). Weight GEMMs: 9.36 vs 15.31 ms
    (**1.64×**, against a 1.82× byte reduction: 8.04 → 4.41 GB modelled).
  - FP8 per-layer linears: **457 GB/s = 81% of the 561 GB/s read peak**, 71.8% of kernel time.
  - bf16 lm_head: one 1.42 ms launch per step at 550 GB/s (98%), **12.8% of kernel time**.
  - Activation-quantization kernels (fused amax/scale before each FP8 GEMM): **4.1%**. Attention: 8.0%.
  - Batch: mean 4.0 running (p10/p50/p90 1/4/7), down from 5.9, because requests finish sooner.
  - Kernels still occupy 59.0 s of the 60 s window: the GPU is not idling more.
- Interpretation:
  - The prediction was partly wrong. vLLM's FP8 linears are more efficient than predicted (81% vs a predicted
    50–75%), and the GEMM speed-up (1.64×) is just above the predicted 1.3–1.6× range.
  - Headroom on the FP8 path, as shares of step time (modelled, not measured):
    - FP8 linears from 81% to ~94% of peak (bf16 reaches that): ~10%;
    - removing activation quantization with a weight-only W8A16 kernel (dequant in the GEMM, bf16 activations): ~4%;
    - FP8 lm_head: ~6%, with a logit-accuracy risk;
    - FP8-KV attention: ≤ ~4%.
  - **Key constraint for the energy claim:** faster steps did not create idle time (59.0 of 60 s busy). At 1.5 req/s
    at least one request is almost always in flight, so the GPU keeps stepping, and the energy window is fixed by the
    schedule. A faster kernel saves energy only if (a) power per unit time drops or (b) the GPU actually idles.
    The likely route is to spend the speed-up on a lower graphics clock: memory-bound GEMMs lose little speed at a
    lower SM clock, while power falls (Phase 0: 1200 MHz = 94.7 W vs 114.9 W).
  - This makes the kernel × clock question the core of the proposal, not a side question. Next evidence needed:
    the judged FP8 screen and the clock sweep.

**Step 4 (bounded) + 6a: clock sweep for bf16 and FP8** (user request, 2026-12-10). Single screening runs on the
primary trace, judged by the frozen judge.
- Change: lock graphics clocks at 900/1200/1500/1800 MHz for bf16 (stock) and for vLLM FP8. Also run FP8 at default
  clock and FP8 + FP8 KV cache at default.
- Hypothesis: decode is memory-bound, so a lower SM clock cuts power more than it slows steps until the GEMMs
  become issue-bound. FP8 has more latency slack, so it can go lower.
- Predicted (written before the runs; baseline 90.2 J/correct, p95 cap 9.18 s):
  - bf16 1500/1800: within ~3% of the baseline (the 115 W limit already holds default near ~1650 MHz).
  - bf16 1200: ~10% lower J/correct and passes latency (p95 ~8.5 s).
  - bf16 900: fails latency.
  - FP8 default: ~5% lower, about like AWQ.
  - FP8 1200: 20–25% lower and passes.
  - FP8 900: ~30% lower; it may pass latency, and it is the likely best passing point.
  - FP8 + FP8 KV: within ±3% of FP8 at the same clock.

**Decision (user, 2026-12-10): config B may use FP8.** B = best judge-passing settings from existing vLLM features,
FP8 included (no bf16-only constraint). Declared before any kernel result, so the kernel (C) must beat FP8 + the
best clock. Direction: a decode kernel that stays memory-efficient at low graphics clocks, FP8 by default.
Next: profile bf16 @ 900 MHz and FP8 @ 900 MHz to see which kernels slow down at low clock.
- Measured (frozen judge, single screening runs; files `results/sweep_clocks.jsonl`, `results/sweep_clocks_fp8.jsonl`,
  `results/sweep_fp8.jsonl`):

  | Config | run_id | Clock | Power | p95 | Acc | J/correct | Saving | Verdict |
  |---|---|---|---|---|---|---|---|---|
  | bf16 @ 900 | clk900-20261210-224250-ec0df6 | 900 | 82.7 W | 11.31 s | 90.0% | 66.6 | +26.2% | FAIL latency |
  | bf16 @ 1200 | clk1200-20261210-224558-daae32 | 1200 | 91.9 W | 8.26 s | 91.0% | 72.3 | +19.9% | PASS |
  | bf16 @ 1500 | clk1500-20261210-224900-6ec771 | 1500 | 104.8 W | 7.61 s | 89.5% | 83.6 | +7.3% | PASS |
  | bf16 @ 1800 | clk1800-20261210-225207-7c027c | 1711 | 114.1 W | 7.17 s | 90.5% | 89.7 | +0.5% | PASS |
  | FP8 @ 900 | clk900-20261210-225521-b20f5c | 900 | 74.5 W | 7.72 s | 92.0% | **57.7** | **+36.1%** | PASS |
  | FP8 @ 1200 | clk1200-20261210-225820-d46703 | 1200 | 82.5 W | 5.63 s | 92.5% | 63.1 | +30.1% | PASS |
  | FP8 @ 1500 | clk1500-20261210-230116-b3e2c4 | 1500 | 94.5 W | 5.19 s | 91.5% | 72.9 | +19.2% | PASS |
  | FP8 @ 1800 | clk1800-20261210-230410-cbacdd | 1799 | 109.2 W | 4.82 s | 92.5% | 83.0 | +8.0% | PASS |
  | FP8 @ default | fp8w-20261210-230705-4d343c | 1898 | 113.8 W | 4.87 s | 93.5% | 85.8 | +4.9% | PASS |
  | FP8 + FP8 KV @ default | fp8w+kv-20261210-230957-4bbfd7 | 1882 | 113.8 W | 4.86 s | 90.0% | 89.0 | +1.4% | PASS |

- Against the predictions:
  - Right: bf16 900 fails latency; bf16 1800 ≈ baseline; FP8 default ≈ −5%; FP8 900 ≈ −30% or better and passes.
  - Wrong: bf16 1200 saved 19.9% (predicted ~10%); bf16 1500 saved 7.3% (predicted within 3%); FP8 1200 saved
    30.1% (predicted 20–25%).
  - FP8 KV: its energy equals FP8's (16,018 vs 16,049 J); its J/correct is higher only because it got 7 fewer
    answers right (180 vs 187). That gap is within answer noise for one run, so no KV effect can be claimed either way.
  - bf16 1800 "beats range" by a hair (89.7 < 89.9 min): one run, inside the noise, so not an improvement.
- Interpretation:
  - Energy ≈ mean power × a fixed ~142 s window, so the clock sets the saving. FP8 buys latency headroom, which lets
    the clock go low: FP8 alone −4.9%, bf16 at a low clock fails latency, together −36.1%.
  - Current best passing point: **FP8 @ 900 MHz, 57.7 J/correct, p95 7.72 s (1.46 s under the cap)**. This is the
    B candidate; it needs a clock below 900 checked, then 3 repeats.

**Step 6a: profiles at 900 MHz** (`profile-bf16-clk900-…`, `profile-fp8-clk900-20261210-231707`)
- Hypothesis (from the user's idea): at low clock, the weight GEMMs stop being memory-bound because the SMs cannot
  issue loads fast enough; the GEMMs, not the small kernels, cause most of the slowdown.
- Measured:

  | | bf16 default | bf16 900 | FP8 default | FP8 900 |
  |---|---|---|---|---|
  | Kernel time per step | 17.01 ms | 24.92 ms | 11.07 ms | 17.43 ms |
  | Weight-GEMM time per step | 15.31 ms | 21.24 ms | 9.36 ms | 13.80 ms |
  | Per-layer weight GEMM bandwidth | 94% | 67% | 81% | **54%** |
  | lm_head (bf16) bandwidth | – | – | 98% | 76% |
  | Mean running batch | 5.9 | 8.6 | 4.0 | 6.2 |

- Interpretation:
  - Confirmed. The GEMMs cause 75% (bf16) and 64% (FP8 linears) of the slowdown at 900 MHz. The rest is the small
    clock-scaled kernels: attention, activation quantization (0.45 → 0.89 ms) and norms.
  - vLLM's FP8 CUTLASS linears fall to 54% of DRAM peak at 900 MHz.
  - Modelled headroom: an FP8 weight GEMM holding ~90% of peak at 900 MHz would cut the linears from 11.99 to
    ~7.2 ms per step. A weight-only W8A16 design that drops activation quantization saves another ~0.9 ms. Together:
    FP8 at 900 MHz runs at about the speed of FP8 at default clock.
  - The energy gain comes from spending that latency headroom on an even lower clock, not from speed itself.
  - Before the proposal: find where B really sits, because FP8 at 900 MHz still had 1.46 s of p95 slack. Run FP8 at
    600 and 750 MHz.

**2026-12-19 Lever 1 extension: FP8 at 600 and 750 MHz** (screen)
- Hypothesis: FP8 at 900 MHz left 1.46 s of p95 slack, so a lower clock can still pass latency and cut J/correct further.
- Change: `--quant fp8`, clock locked at 600 and 750 MHz; all else baseline.
- Predicted: 750 MHz passes, ~53–55 J/correct; 600 MHz is borderline on latency (p95 near the 1.25× cap).
- Measured (frozen judge; `results/sweep_clocks_fp8.jsonl`):
  - FP8 @ 600 (`clk600-20261219-212000-d3404a`): 66.9 W, p95 10.57 s, acc 93.0%, 51.9 J/correct (+42.5%), **FAIL latency**.
  - FP8 @ 750 (`clk750-20261219-212401-4d59a7`): 72.4 W, p95 8.87 s, acc 93.5%, **55.5 J/correct (+38.4%)**, PASS.
- Interpretation: both predictions held. FP8 @ 750 is the new B candidate, with only 0.31 s of p95 slack (cap 9.18 s), so
  the 3 repeats may not all pass. Below 750 MHz latency binds, which is exactly where a faster low-clock GEMM would help.
- Marlin check (vLLM 0.35.0 source): a weight-only FP8 GEMM (`MarlinFP8ScaledMMLinearKernel`) ships with vLLM and is forced by
  `--linear-backend marlin`; auto-selection picks CUTLASS. It is an existing feature, so it goes into B's search before
  the kernel proposal is final. Next: FP8 + Marlin screen at 750 and 900 MHz.

**2026-12-19 B search: FP8 + Marlin W8A16 (`--linear-backend marlin`) at 750 and 900 MHz** (screen)
- Hypothesis: Marlin streams FP8 weights with bf16 activations, so it skips activation quantization and may hold
  bandwidth better than CUTLASS W8A8 at low clock.
- Predicted: at 900 MHz p95 ≤ 7.0 s (CUTLASS 7.72 s), J/correct within ±3% of 57.7 (same clock ≈ same power);
  at 750 MHz p95 ~8.0 s, passing with more slack than CUTLASS. If Marlin is slower than CUTLASS, both p95s rise and 750 fails.
- Measured (frozen judge; `results/sweep_marlin.jsonl`; server log confirms Marlin, activations unquantized):
  - Marlin @ 750 (`marlin-clk750-20261219-212735-51e86e`): 72.4 W, 10,323 J, p95 8.20 s, acc 91.5%, 56.4 J/correct (+37.5%), PASS.
  - Marlin @ 900 (`marlin-clk900-20261219-213059-5f0627`): 77.3 W, 10,964 J, p95 7.03 s, acc 91.0%, 60.2 J/correct (+33.2%), PASS.
- Against prediction: Marlin is faster at low clock (p95 −0.67 s at 750, −0.69 s at 900) and passes 750 with 0.98 s slack
  (CUTLASS 0.31 s). But at 900 it draws more power (77.3 vs 74.5 W): +4.4% J/correct, outside the ±3% guess. At 750 the
  energy matches CUTLASS (10,323 vs 10,384 J); the J/correct gap is 4 fewer correct answers, within single-run noise.
- Interpretation: Marlin trades its speed for power at the same clock; its only possible energy win is passing latency
  at a clock between 600 and 750 where CUTLASS fails. Next: Marlin @ 650 screen, and an nsys profile of Marlin @ 750.
  B candidate stays FP8 CUTLASS @ 750 (55.5) until then.

**2026-12-19 B search: FP8 + Marlin @ 650 MHz** (screen)
- Hypothesis: Marlin's ~0.7 s p95 advantage lets it pass latency below 750 MHz, where CUTLASS fails (600: 10.57 s).
- Predicted: p95 ~9.0 s (borderline vs the 9.18 s cap), ~69–70 W, J/correct ~53–54, i.e. a few % below CUTLASS @ 750 if it passes.
- Measured: Marlin @ 660 (driver step for 650; `marlin-clk650-20261219-214301-c36fa1`): 70.9 W, 10,130 J, p95 8.67 s,
  acc 92.5%, **54.8 J/correct (+39.3%)**, PASS.
- Against prediction: passed with more slack than predicted (0.51 s vs ~0.2 s); 70.9 W and 54.8 J/correct are in range.
- Interpretation: new best screen. Energy is 2.4% below CUTLASS @ 750 (10,130 vs 10,384 J), a single run each, so it is
  not yet a real difference. B candidates: Marlin @ 660 and CUTLASS @ 750; decide on 3 repeats.

**2026-12-19 Config B repeats: FP8 Marlin @ 650 vs FP8 CUTLASS @ 750, 3 each, interleaved** (`results/b_repeats.jsonl`)
- Hypothesis: the screens' 2.4% energy gap (10,130 vs 10,384 J) is real: Marlin @ 660 MHz draws ~1.5 W less over the same window.
- Predicted: both pass all 3 repeats. Marlin @ 650 mean ~54.5–55.5 J/correct, CUTLASS @ 750 ~55–56. The gap in mean energy
  stays at 1–3%. CUTLASS @ 750 risks a latency fail (0.31 s slack); Marlin is safer (0.51 s).
- Measured (frozen judge; baseline 90.2, range [89.9, 90.7]):

  | Run | J/correct | p95 | Acc | Energy | Verdict |
  |---|---|---|---|---|---|
  | marlin-clk650-20261219-215914-c36fa1 | 56.55 | 8.66 s | 90.0% | 10,180 J | PASS |
  | clk750-20261219-220236-4d59a7 | 57.34 | 9.49 s | 91.5% | 10,494 J | FAIL latency |
  | marlin-clk650-20261219-220559-c36fa1 | 56.67 | 8.67 s | 90.0% | 10,200 J | PASS |
  | clk750-20261219-220929-4d59a7 | 56.30 | 9.34 s | 92.5% | 10,415 J | FAIL latency |
  | marlin-clk650-20261219-221336-c36fa1 | 55.09 | 8.83 s | 91.5% | 10,082 J | PASS |
  | clk750-20261219-221642-4d59a7 | 54.79 | 8.78 s | 94.0% | 10,301 J | PASS |

  - Marlin @ 660: 3/3 PASS, mean **56.11** J/correct, range [55.09, 56.67], max dev 1.8%, **saving 37.8%**, beats the
    baseline range.
  - CUTLASS @ 750: **1/3 PASS** (2 latency fails, p95 9.34–9.49 s vs cap 9.18 s), mean 56.14.
- Against prediction: Marlin passed 3/3 as predicted, but its mean (56.1) is above the predicted 54.5–55.5. CUTLASS @ 750
  failed latency twice, the predicted risk. Marlin used 2–3% less energy per run, but J/correct ties because Marlin got
  1–4 fewer answers right per run (90–91.5% vs 91.5–94%); one screen is not enough to call that an accuracy effect.
- **Decision: config B = FP8 + `--linear-backend marlin` @ 650 MHz (driver 660), 56.11 J/correct, −37.8% vs A.**
  CUTLASS @ 750 is rejected: it does not reliably pass latency. Kernel C must beat B's range [55.09, 56.67].

**2026-12-19 Step 6a: profile config B (FP8 Marlin @ 650 MHz)**
- Hypothesis: Marlin's per-layer GEMMs hold more DRAM bandwidth at low clock than CUTLASS FP8 did at 900 MHz (54%), and there
  is no activation-quant kernel.
- Predicted: per-layer weight GEMMs at 60–70% of the 561 GB/s read peak; no `scaled_fp8_quant`/per-token quant kernels;
  weight GEMMs ≥ 75% of kernel time; step time ~15–17 ms.
- Measured (`profile-marlin-clk650-20261219-222109`; 660 MHz; 60 s window; peak 561.3 GB/s):
  - Kernel time 59.31 s of 60 s. Weight GEMMs 77.3% (Marlin 61.9% + 3.2% + 1.1%; bf16 lm_head 10.4%), attention 14.4%,
    norms 4.8%, copies 2.5%, activation 0.8%. **No activation-quant kernels** (Marlin keeps activations bf16).
  - 3,250 steps; **18.25 ms per step**, of which weight GEMMs 14.10 ms. Mean running batch 6.5 (p10/p50/p90 2/7/10).
  - Per-layer Marlin GEMMs: **299 GB/s = 53% of peak** (12.15 ms/step for 3.64 GB modelled). lm_head (bf16): 400 GB/s = 71%.
- Against prediction: no activation quant and GEMMs ≥ 75% held. Bandwidth was predicted 60–70% and is 53%, about the same as
  CUTLASS FP8 at 900 MHz (54%). The step was predicted 15–17 ms and is 18.25 ms.
- Interpretation: at 660 MHz, Marlin's speed edge comes from dropping activation quant, not from better GEMM bandwidth.
  The per-layer GEMMs still waste ~half the DRAM bandwidth. Modelled headroom: at 90% of peak they would take ~7.2 ms instead
  of 12.15 ms per step (−4.9 ms, ~27% of step time). Attention is now the second target (14.4%, ~2.6 ms/step).
  The kernel target stands: a W8A16 decode GEMM that stays near peak at low clock without drawing more power.

**2026-12-19 Step 6a: kernel proposal written** (`kernel/PROPOSAL.md`)
- Target: the per-layer W8A16 FP8 GEMM at low clock (Marlin at 53% of peak at 660 MHz). Expected 3–6% beyond B, only if
  the kernel lets the run pass latency at ≤ ~600 MHz without more power.
- Flagged a conflict with plan.md: C = B's settings unchanged is expected to save ~0, because the gain needs a lower clock.
  Proposed reporting: C (headline, per plan.md) plus C* (retuned clock, reported separately). Awaiting the user's decision.
- **User decisions (2026-12-19, before any kernel result):** (1) report both C (B's settings + kernel, headline per
  plan.md) and C* (kernel at its lowest passing clock, reported separately); (2) build the held-out sets for Step 6b.

**2026-12-19 Step 6b: held-out sets declared and built** (`kernel/HELDOUT.md`, user-approved)
- `trace/make_trace.py` gained `--exclude` and `--arrival-seed`. With neither given, the primary trace regenerates
  byte-identical (checked).
- H1: `trace/heldout_r1.5.jsonl`: 200 GSM8K test questions disjoint from the primary (0 overlap, checked), question seed 1,
  same arrival schedule as the primary (checked). Prompt tokens 72–233, mean 108.8 (primary 71–179, mean 104.1).
- H2: the existing 3 req/s trace. H3: microbenchmark shapes M 11–16.
- **Blocker:** the frozen judge only loads the primary baseline's run_ids from `judge/experiment.json`, so it cannot judge
  H1/H2 against their own baselines. This needs a judge change, so I asked the user.

**2026-12-19 Judge change (user-approved): per-trace frozen manifests**
- Why: after the freeze the judge loaded only the primary baseline run_ids, so H1 (held-out questions) and H2 (3 req/s)
  could not be judged against their own baselines.
- Change: `judge/workloads/<name>.json` holds frozen extra-trace manifests, created only by `--freeze-workload NAME`
  (needs a frozen primary with a matching hash, a qualified stock baseline, the same identity as the primary except the trace,
  a trace not already frozen, and never overwrites). The hash file covers them too. Thresholds and checks are unchanged.
- Checks: 7 new tests (142 pass). Old and new judge code give **byte-identical verdicts on all 33 existing trace records**
  and an identical baseline. Re-frozen with `--freeze --refreeze`: `experiment.json` byte-identical (sha `30b71536…`),
  judge.py sha `835f1586…` → `a563965e…`.
- Next for H1/H2: stock A × 3 on each trace, then `--freeze-workload heldout-r1.5` / `r3`.
- H2 frozen: `judge/workloads/r3.json` from `results/baseline.jsonl` (the 3 Phase 1 stock runs at 3 req/s, 47.1 J/correct,
  max dev 0.6%). H1 still needs its stock A × 3 runs before `--freeze-workload heldout-r1.5`.

**2026-12-20 H1 stock baseline (A × 3 on `trace/heldout_r1.5.jsonl`)** → `results/baseline_heldout_r1.5.jsonl`
- Purpose: H1's own frozen stock baseline, taken before any kernel result.
- Predicted: same arrival schedule and similar prompts (mean 108.8 vs 104.1 tokens), so mean power ~114 W and energy ~16,000 J
  like the primary. Accuracy 87–93% (different questions); J/correct 87–94; max deviation < 2%, so it qualifies.
- Measured (judge, frozen as `judge/workloads/heldout-r1.5.json`): `baseline-20261220-135110-0c380e`, `-135416-`, `-135715-`:
  114.2–114.3 W, 16,682–16,709 J, acc 93–94%, p95 7.92–7.94 s. **Mean 89.1 J/correct [88.8, 89.7], max dev 0.7%: QUALIFIED.**
- Against prediction: power, J/correct and spread as predicted. Accuracy 93.7% sits at the top of the 87–93% guess (the
  primary's is 89.8%), so these questions are a little easier. The window is 146 s vs ~142 s.
- Kernel code written meanwhile (CPU only): `kernel/w8a16.py`, `kernel/check_w8a16.py`, `kernel/bench_w8a16.py`,
  `tests/test_w8a16_plan.py`. No kernel result has been seen yet; H1 was frozen first.

**2026-12-20 Step 6c: W8A16 kernel correctness** (`python -m kernel.check_w8a16`)
- **ALL PASS (49 cases):** the 4 Qwen3-4B shapes at M = 1–10, plus odd K (1000), tiny (64×48) and K = 2600. Max relative error vs the fp32
  reference: Triton 1.4e-4 to 3.6e-3, Marlin 1.5e-4 to 5.7e-3. Triton is never worse than Marlin (tolerance: Marlin + 1e-3).
- Next: `bench_w8a16 tune --clock 660` (discovery shapes, M = 8), then `bench` at 1800/1200/900/660/500 MHz.
  Prediction (PROPOSAL §8): at 660 MHz the Triton kernel reaches ≥ 75% of the read peak on all 4 shapes and Marlin ≤ 60%;
  Triton's power is no more than Marlin's + 2 W, with ≥ 25% less energy per GEMM.
- First `tune` at 660 MHz was **invalid**: gate_up reached 640 GB/s, above the 561 GB/s DRAM read peak. Cause: the GPU has a
  64 MiB L2 and each weight matrix is 10–48 MiB, so 50 back-to-back calls read the weights from L2. Serving reads 4.4 GB
  per step from DRAM, so this would have flattered both kernels. Discarded `kernel/tuned.json`. Fix: each call rotates
  through weight copies totalling ≥ 256 MiB (4× L2), and anything above the DRAM peak is refused or flagged. Re-tuning.
- Re-tune at 660 MHz, cold weights (`kernel/tuned.json`, M = 8): qkv 349 GB/s (62%), o 293 (52%), gate_up 386 (69%),
  down 343 (61%). Every shape is below the DRAM peak (valid). Well short of the ≥ 75% predicted for prediction 1. Marlin
  under the same cold conditions is measured by `bench` next.

**2026-12-20 Step 6c: W8A16 Triton vs Marlin microbenchmark** (`kernelbench-20261220-140307`, `results/kernel_bench.jsonl`)
- Setup: cold weights (≥ 256 MiB rotation), CUDA graphs of 50 calls, 5 s energy loop each, clocks 1800/1200/900/660/500,
  M = 1/4/8/10, 4 discovery shapes. 160 records, none above the DRAM peak, sample coverage 1.0 everywhere.
- Sum over the 4 linears of one layer (M = 1–8):

  | Clock | Triton time vs Marlin | Triton energy/call vs Marlin |
  |---|---|---|
  | 1800 (power-limited, ~1.4–1.5 GHz real) | −5.2 to −5.5% | −1.0 to −2.1% |
  | 1200 | −7.9 to −8.4% | **+6.7 to +9.8%** |
  | 900 | −8.3 to −8.8% | **+2.6 to +8.3%** |
  | 660 | −10.2 to −10.5% | **+4.5 to +6.3%** |
  | 500 (510 real) | −10.2 to −10.7% | **+4.4 to +8.2%** |

  Per shape at 660: Triton 52–68% of peak vs Marlin 42–64%. Triton draws +8 to +20 W more while running.
- Against the predictions (PROPOSAL §8):
  1. ≥ 75% of peak at 660 (Marlin ≤ 60%): **REJECTED.** Triton reaches 52–68%. Faster than Marlin, but well short.
  2. Advantage grows as the clock falls: **holds weakly** (−5% at 1800 → −10% at 660, flat to 500).
  3. ≤ Marlin + 2 W and ≥ 25% less energy per GEMM: **REJECTED.** +8 to +20 W, and +4 to +10% energy per GEMM at ≤ 1200 MHz.
- Interpretation:
  - Same pattern as Marlin vs CUTLASS: the speed is bought with power. The kernel moves the same bytes ~10% faster
    but spends more SM energy per byte (M is always padded to 16 rows, plus split-K partial traffic and more CTAs).
  - The C* route fails on this evidence. Triton @ 500 MHz matches Marlin @ 660 on GEMM time (307 vs 319 µs per layer,
    M = 1), but still uses +4–8% energy per layer. A lower clock cannot recover energy the kernel spends per byte.
  - **Kernel gate (proposal predictions 1 and 3) fails.** Per plan.md this is the "isolated gains vanish /
    explained limit" outcome unless a design that LOWERS energy per byte is found. Integration is not worth starting
    on this version. Decision needed from the user.

**2026-12-20 Decision (user): one bounded, energy-first kernel iteration (~1 day), kill criterion fixed BEFORE any new result**
- Changes to try: (a) a CUDA-core path for small batches (no padding to 16 rows); (b) tile parameters tuned for
  measured energy per call instead of time, on the discovery shapes only.
- **Kill criterion:** a fresh, interleaved bench at 660 MHz (M = 1, 4, 8, 10). For each shape, compare the best Triton variant's
  energy per call, averaged over M, with Marlin's. If **no shape** is ≥ 3% below Marlin, stop kernel work and report the
  null result. Integration only goes ahead if the **sum over the 4 linears** (one layer) is also ≥ 3% below Marlin at 660 MHz.
- Code for the iteration: CUDA-core path `cc` in `kernel/w8a16.py` (no 16-row padding; products accumulate elementwise
  and are reduced over K once). The correctness check now covers both paths: **49/49 PASS**, never worse than Marlin
  + 1e-3. `bench_w8a16 tune-energy` picks tiles by measured energy per call (2 s loop each, 660 MHz, tc at M = 8,
  cc at M = 4, discovery shapes only). `bench --energy-tuned` then compares Marlin, triton-tc and triton-cc interleaved.
- **Energy tuning invalid (16:22–16:58):** the laptop went on battery at 16:31:45 (upower), and the driver cut the GPU limit to
  50 W. `tune-energy` checked the machine state only at the start, so it did not notice. Its "frugal" picks (~42 W)
  are a power-cap artifact. `kernel/tuned_energy.json` discarded (never committed). The follow-up bench refused to start
  (machine-state check). Earlier runs are unaffected: `kernelbench-20261220-140307` and the H1 baselines passed their
  after-run state checks. Fix: both benchmark modes re-check AC and the power limit before and after every measurement.
  Waiting for AC to redo the tuning and the bench.
- **Energy tuning re-run crashed (2026-12-20, ended 18:37:29).** On AC, 660 MHz. Done before the crash: qkv tc/cc, o tc/cc and
  gate_up tc. It crashed during gate_up cc, at a candidate that wasn't logged. `CUDA error: unspecified launch failure`.
  Kernel log: Xid 31 MMU fault (ENGINE GR0_PBDMA0, FAULT_PDE, virtual read), then Xid 154 "GPU recovery action:
  Node Reboot Required". `nvidia-smi -q` shows Recovery Action = Reboot. The cause is not established. The same cc
  candidate grid on gate_up finished without error in the earlier (battery) run. The kernel's loads and stores are all
  masked by M/N/K, so a deterministic out-of-bounds access is not obvious, but it is not ruled out either.
  Partial picks are not saved, so nothing from this run is used. The tuning took far longer than estimated
  (273 cool-down waits). Changes: log each candidate with a timestamp, and save picks after each shape
  (`kernel/tuned_energy.partial.json`). Before the next tune: reboot, then run compute-sanitizer memcheck on the full
  cc grid for gate_up. No GPU work until the reboot.

**2026-12-23 Repo upkeep (CPU only; no GPU runs, no new measurements)**
- `a8d9236` `kernel/analyze_profile.py`: falls back to built-in Qwen3-4B dimensions when the model is not in the HF cache.
- `9a384c1` `tests/test_analyze_profile.py`: pins kernel categories and the byte model. The committed profile
  `profile-marlin-clk650-20261219-222109` still gives 18.25 ms per step and 53% of the read peak.
- `7e516c2` `tests/test_cheat_records.py`: covers the busy-energy cheat record builder (judge test d).
- `4b578c6` `.github/workflows/tests.yml`: CI runs the CPU tests and re-judges the frozen baseline from its raw files.
- `9289751` `README.md`: adds config B (56.11 J/correct, −37.8% vs A) and the first kernel microbenchmark
  (`kernelbench-20261220-140307`: faster than Marlin, but more energy per call at ≤ 1200 MHz).
- `26e6108` `AGENTS.md`: ticks lever 1, lever 3, 6a and 6b, notes what was not run, and adds `kernel/` to the layout.
- Checks: 226 tests pass locally, and CI passes. `judge/`, the traces and `results/` are unchanged.
- Next is unchanged: reboot, then memcheck the gate_up cc grid before re-running the energy tuning.

**2026-12-25 Step 6c: memcheck of the gate_up cc grid** (after the reboot; `compute-sanitizer` 2026.4.0, no energy measured)
- Hypothesis: the 2026-12-20 crash came from an out-of-bounds access in the cc kernel or its reduce kernel.
- Setup: gate_up (K = 2560, N = 19456), M = 4, the `tune-energy` cc grid: 64 launches (8 of 72 are refused by
  `plan_launch`). 4 KiB padding, default clocks. Eager pass: one call each, exact-sized allocations, PyTorch caching off.
  Graph pass: 50-call CUDA graphs with 6 weight copies, as in the tuner, each replayed twice.
- Positive control: an output buffer half the needed size gives 469 errors, so the setup detects overflows. It also
  logged one Xid 43 (21:15:23), which is expected from the planted error. Recovery action stayed None.
- Measured: **0 errors in both passes.** Max relative error vs fp32: 2.8e-3. No further Xid.
- Interpretation: the hypothesis is not supported. The original Xid 31 was on GR0_PBDMA0 / HUBCLIENT_ESC (command fetch,
  not a shader load), and `modprobe` hit the same fault on CE2_PBDMA0 a second later. That points towards driver or GPU
  state, but the cause is still not established.
- Not covered: the 660 MHz lock, and the tuner's sustained 2 s replay loops. The crash could recur in the next tune.

**2026-12-25 Step 6c: energy tuning re-run at 660 MHz** (`bench_w8a16 tune-energy`; third attempt, discovery shapes only)
- Hypothesis: tile choices picked by measured energy per call can bring the Triton kernel below Marlin, mainly through the
  cc path at small M, which does no 16-row padding.
- Setup: 448 launches (tc at M = 8, cc at M = 4), 2 s loop each, start temperature ≤ 50 °C, AC, `performance` profile
  (it was `balanced`, now set back). Log: `results/raw/tune-energy-20261225-211914/tune.log`.
- Predicted (before the run): energy-tuned tc uses 2–5% less energy per call than the time-tuned tc did, so it lands near Marlin,
  not clearly below it. cc at M = 4 is slower than tc at M = 8 but draws less power. No repeat of the Xid 31.
- This run only picks tiles. The kill criterion (2026-12-20) is decided by the interleaved bench that follows.
- **Interrupted at 22:15 after 311 of 448 launches:** the laptop lost AC power, the limit fell to 50 W, and the state check stopped
  the run. No new Xid. Five of the eight picks were finished, with AC and the limit checked around every launch, so
  they are kept: qkv tc/cc, o tc/cc, gate_up tc.
- Added `tune-energy --resume`: keeps finished picks from `tuned_energy.partial.json` and refuses if the clock, loop length or start
  temperature differ. `_settings` was added by hand to this partial file (the run used the defaults: 660 MHz, 2 s, 50 °C).
  Resumed the same evening for gate_up cc, down tc and down cc.
- **Resume stopped too (22:16):** AC dropped again on the third launch and came back seconds later (upower: online at 22:16:10).
  No new Xid, no new picks. AC is flapping, so the cable, adapter or socket needs checking before another run.
  Still to tune: gate_up cc, down tc, down cc. The bench has not been started.
- User checked the charger; resumed again 2026-12-25 22:17 (`tune-resume2.log`).
- **Tuning complete (22:33, `kernel/tuned_energy.json`):** the last 176 launches ran without an AC drop or a new Xid. gate_up cc ran its
  whole grid at 660 MHz, so the 2026-12-20 crash did not repeat. Picks, µJ per call in the 2 s tuning loops:

  | Shape | tc, M = 8 | % of peak | cc, M = 4 | % of peak |
  |---|---|---|---|---|
  | qkv | 3462.5 | 55% | 6638.0 | 26% |
  | o | 2453.2 | 49% | 4219.5 | 24% |
  | gate_up | 10195.3 | 67% | 17464.1 | 38% |
  | down | 5591.6 | 58% | 10068.0 | 27% |

  Each pick is the minimum of many single noisy readings, so these values are biased low. They are not results.

**2026-12-25 Step 6c: kill-criterion bench at 660 MHz** (`bench --clocks 660 --ms 1,4,8,10 --energy-tuned`)
- Hypothesis: energy-tuned tc tiles use less energy per call than Marlin at 660 MHz.
- Predicted (before the run, after seeing the tuning picks): tc 3–10% below Marlin on at least 2 shapes, and the four-linear sum
  3–8% below. cc is well above Marlin at M = 4–10 and closest at M = 1, but never the better variant.
- Decision: the 2026-12-20 criterion, unchanged. Known limit: within each cell the order is fixed (Marlin, tc, cc).
- Measured (`kernelbench-20261225-223359`, `results/kernel_bench.jsonl`): 48 records at 660 MHz, coverage 1.0, none above the DRAM peak, AC on
  throughout, no new Xid. µJ per call, averaged over M = 1/4/8/10:

  | Shape | Marlin | tc | tc vs Marlin | cc | cc vs Marlin | tc time vs Marlin |
  |---|---|---|---|---|---|---|
  | qkv | 3859 | 3966 | +2.8% | 12533 | +225% | −7.2% |
  | o | 2892 | 2821 | **−2.5%** | 6254 | +116% | −16.9% |
  | gate_up | 11153 | 11958 | +7.2% | 35202 | +216% | −4.4% |
  | down | 6064 | 6301 | +3.9% | 20008 | +230% | −8.3% |
  | **Sum (one layer)** | 23968 | 25046 | **+4.5%** | 73997 | +209% | −7.7% |

- **Kill criterion MET: stop kernel work.** No shape is ≥ 3% below Marlin (best: o, −2.5%), and the layer sum is 4.5% above.
  No integration. C and C* are not run, so `1 − E_C/E_B` has no measured value; the kernel result is a null at the microbenchmark.
- Against prediction: tc was predicted 3–10% below Marlin and is 4.5% above: **wrong**. cc is never the better variant: right,
  and even at M = 1 it is 15–39% above Marlin.
- The prediction relied on the 2 s tuning loops, which read well below the 5 s bench loops for the same tiles, on top of
  picking minima. Marlin was never measured in those loops, so that comparison was not like for like.
- Noise: Marlin's own cells moved −2.5% to +6.1% against the 2026-12-20 bench, so o's −2.5% is not a clear saving either.
- Interpretation: energy tuning did not change the pattern. Triton moves the weights ~8% faster but draws ~8–11 W more, so
  each call costs more energy. Without padding, cc avoids tensor cores but runs so long that it costs far more.
- Check on the loop length: measured power is ~9–10 W lower in the first 2 s of each tc and Marlin loop than afterwards, at the
  same call time. That explains the low tuning values. Skipping the first 2 s of every bench loop gives the same verdict:
  o −2.1%, the other shapes +3.5% to +6.8%, layer sum +4.5%.

**2026-12-26 — CPU-only engineering review.** Replayed the frozen judge on the archived records and the selector on screens plus cheats. Marlin repeats in results/b_repeats.jsonl confirm 56.11 J/correct. Recomputed the four-projection sum for kernelbench-20261225-223359 (+4.5% energy). The stop stands. See review/README.md for power freshness, graph sizes and correctness coverage. No GPU runs or changes to the judge, inputs or results.

**2026-12-26 — CPU-only rebuttal review.** Reproduced kernel.bounds and checked request overlap, power fits and clock assumptions. In kernelbench-20261220-140307 at 660 MHz the time-tuned Triton four-projection sum used 5.3% more energy than Marlin despite a lower fitted power slope. See review/REBUTTAL_RESPONSE.md. No GPU run or change to frozen evidence.

**2026-12-26 — Kernel follow-up proposal, CPU inspection only.** Inspected cached Triton PTX and SASS for gate/up. At M=8, kernelbench-20261225-223359 reported 12.33 mJ per Triton tensor-core call vs 11.44 mJ for Marlin. Proposed isolating FP8 conversion cost in review/GATE_UP_EXPERIMENT.md. No GPU run, new kernel or change to the stop decision.

**2026-12-26 — FP16 weight path for gate_up: plan and prediction, written before any energy run.** New experiment, prompted by
review/GATE_UP_EXPERIMENT.md. The W8A16 stop decision of 2026-12-25 stands; this has its own rule.

- Seen so far (compile probe only, no energy): the gate_up tensor-core hot loop has 294 instructions, of which 128 convert weights
  FP8 -> FP16 -> FP32 -> BF16. Stopping at FP16 gives 153 instructions with the same error on one random input.
- Hypothesis: those extra conversions are a material part of the power gap to Marlin.
- Change: weights FP8 -> FP16 and an FP16 tensor-core multiply; activations BF16 -> FP16, either once per call (`fp16`) or inside the
  kernel (`fp16-inline`). FP8 storage, tile, FP32 accumulator, scales and BF16 output unchanged. Control `t1` has the same simplified
  bounds checks but keeps BF16, so `fp16` vs `t1` isolates the format.
- Gate 0, activation range: every input of the 144 linears must stay below 65,504 / 4 on the primary questions and B's own answers.
  If not, the activations need scaling and the benchmark waits.
- Gate 1, correctness: all 256 FP8 values decode exactly; tuned launches at M = 1-10 within Marlin's error + 1e-3 (unchanged tolerance).
- Measurement: 660 MHz, gate_up, implementations alternated in rotating order, load pre-roll before each block, Marlin measured twice
  per round as a noise control. Primary comparison: energy per call at M = 8, paired by round. Also M = 1, 4, 10.
- Prediction at M = 8: `fp16` uses 5-10% less energy than the current kernel and lands between 3% below and 2% above Marlin.
- Rule: competitive only if the mean over M = 1/4/8/10 is >= 3% below Marlin and the M = 8 gap exceeds the Marlin-vs-Marlin gap. Then
  extend to the other shapes. Otherwise report the mechanism result and stop. No serving claim either way.

**2026-12-26 — FP16 weight path: result, `fp16bench-20261226-104719`.** gate_up, 660 MHz, 48 blocks of 10 s, every sample at 660 MHz,
coverage 1.000. Energy per call against Marlin, paired by round:

| M | Rounds | current | fp16 | fp16-inline | Marlin repeated |
|---|---|---|---|---|---|
| 8 (primary) | 4 | +8.51% | +6.52% | +7.41% | +0.08% (range −0.33 to +0.83) |
| 1 | 2 | +7.02% | +4.81% | +5.49% | – |
| 4 | 2 | +8.06% | +5.62% | +6.78% | – |
| 10 | 2 | +5.69% | +3.81% | +4.77% | – |
| **Mean** | | **+7.31%** | **+5.18%** | **+6.11%** | – |

- Gate 0 PASS: largest activation 8,512 (`down`, prompt positions); gate_up 384. Gate 1 PASS: 60/60 with the tuned launches,
  including all 256 FP8 values and real gate_up activations. This also checks the tuned tensor-core launches, never checked before.
- **Rule NOT met: stop.** Needed >= 3% below Marlin on average; `fp16` is 5.18% above. Not extended to other shapes.
- Prediction WRONG. Predicted 5-10% below the current kernel and −3% to +2% against Marlin. Measured −1.8% (paired) and +6.5% at M = 8.
- Mechanism, from the archived binaries (hot-loop instructions): `current` 292-293, `t1` 272, `fp16-inline` 244-246, `fp16` 171. The inline
  version removes the weight detour but converts activations in the loop, which puts most of the instructions back.
- At M = 8 against `t1`, `fp16` (37% fewer instructions) saves 1.2% energy and `fp16-inline` 0.4%. Conversion is a real but minor cost.
- `fp16` is 4.4% (about 6 us) slower than `t1`, `fp16-inline` is not: most likely the separate activation copy each call. That copy also
  costs energy, so `fp16` understates the format change. MODEL: at 30-60 W for those 6 us, removing it would still leave ~+3.5-5% at M = 8.
- Not explained yet: all variants stage the weights through shared memory (LDGSTS, then LDS.64) with two barriers per iteration. Whether
  that is the rest of the gap is a hypothesis, not a finding (T3 in review/GATE_UP_EXPERIMENT.md).
- The archived `current` binary has SHA-256 `4b28fe57e8e9...`, the one review/GATE_UP_EXPERIMENT.md inspected: its identity is confirmed.
- Limits: random weights and activations in the energy loops; one session; 2 rounds only at M = 1, 4, 10.

**2026-12-26 — Output-head screening test: plan and prediction, written before the run.** Feasibility only: no kernel, no energy claim.

- Idea: lm_head is still BF16 in config B (0.78 GB per step, 10.4% of kernel time). Score all 151,936 tokens with 4-bit weights, keep the
  top K, re-score those with the original BF16 weights. Requests are greedy, so only the top token matters.
- Hypothesis: the 4-bit top 32 always contains the full head's winner, and an error bound can prove it for most tokens.
- Method: bf16 Qwen3-4B, teacher forcing on B's archived primary answers, every answer position. The target is EVERY token whose
  BF16-rounded score ties for first. Weight formats: int4 with one scale per row, per 128 and per 32 weights; int8 per row; FP8 per tensor.
- Bound: exact score <= screened score + sum over groups of |error row| x |hidden|. A position is proven at K if no token outside
  the top K (ranked by that upper bound) could reach the winning score.
- Prediction: int4 per 32 or per 128 keeps the winner in the top 32 at every position; int4 per row misses < 0.1%. The bound is loose:
  int4 proves < 50% of positions at K = 32, int8 > 90%.
- Rule: GO if a 4-bit format has zero misses at K = 32 and <= 5% unproven positions. If zero misses but the bound fails, the 4-bit design has no
  guarantee: consider int8 screening or ask the user. If misses occur, 4-bit is dropped.
- Note: an lm_head-like shape is held-out set H3 for the old kernel. This test runs no kernel on it; building a head kernel would use it up.

**2026-12-26 — Output-head screening test: result (`results/head_screen.json`).** 53,803 answer positions, 200 primary questions.

| Screen | GB read (BF16 0.78) | Winner missed at K = 8 or more | Worst winner rank | Unproven, K = 32 / 64 / 256 (bound per 128) |
|---|---|---|---|---|
| int4 per row | 0.19 | 0 | 6 | 12.3% / 6.6% / 1.9% |
| int4 per 128 | 0.20 | 0 | 5 | 3.7% / 1.8% / 0.4% |
| int4 per 32 | 0.22 | 0 | 5 | 1.6% / 0.6% / 0.1% |
| int8 per row | 0.39 | 0 | 3 | 0.0% / 0.0% / 0.0% |
| FP8 per tensor | 0.39 | 0 | 4 | 0.0% / 0.0% / 0.0% |

- **Rule met: GO.** int4 per 128 and int4 per 32 have zero misses at K = 32 and at most 3.7% unproven positions. The bound was never violated.
- Prediction: recall right (int4 per row did better than predicted: no misses). WRONG on the bound: at K = 32 int4 proves 88-98%, not < 50%.
- Screening alone is not enough: at K = 1 int4 picks a different token at 1.8-1.9% of positions, so the re-score is needed.
- The full head serves a whole batch, so one unproven row makes the step fall back. MODEL, 8 independent rows, bound per 128: int4 per 128 at
  K = 32 falls back on ~26% of steps; int4 per 32 at K = 256 on well under 2%. Design choice: int4 per 32, K = 256.
- Limits: hidden states come from the BF16 model on B's text, not from B's FP8 layers; reference scores are FP32 maths rounded to BF16, so the
  vLLM head's own rounding can differ; 0.73% of positions tie exactly in BF16, so the tie rule must match vLLM's; no kernel, time or energy yet.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter kernel: plan and prediction, written before any kernel run.** Approved by the user, including use of the
lm_head shape (K = 2560, N = 151,936), which was held-out set H3 for the W8A16 kernel. That kernel is stopped; from here the shape is
discovery data and can no longer serve as a held-out check.

- Design: int4 weights, one FP16 scale per 128. Changed from "top 256 + fallback" to a threshold, so there is no sort and no fallback:
  1. screen all tokens; store only the best token per tile and the highest upper bound per 16 tokens, never the logits;
  2. re-score the screen's winner exactly, which gives a floor the true winner must reach;
  3. re-score exactly every 16-token block whose upper bound reaches the floor; the winner is the best of those, lowest index on ties.
- Correctness gate: on all 53,803 archived positions, the token equals the lowest-index argmax of FP32 scores rounded to BF16. Differences from
  the real BF16 head are counted separately (its own FP32 rounding order can differ at near-ties).
- Measurement: 660 MHz, real hidden states, alternating blocks as in bench_fp16. Rivals: BF16 head + argmax (today), Marlin FP8 + argmax,
  Marlin int4 + argmax. The Marlin rows do NOT guarantee the same token.
- Prediction: 50-60% less energy than the BF16 head, 15-25% less than Marlin FP8, 0-10% more than bare Marlin int4.
- Rule: integrate only if the correctness gate passes and the mean over M = 1/4/8/10 is >= 30% below the BF16 head AND >= 3% below Marlin FP8.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter: tuning before the energy run (timing only, 660 MHz, M = 8).** First version 885 us; the screen was ~730 us of it.
Storing the int4 weights and scales in the order the kernel reads them (tile-major) cut the screen to ~630 us and the head to 769 us. Reference
points: BF16 head 2,004 us, Marlin FP8 1,060 us, Marlin int4 591 us. Fixed for the energy run: block_n 64, chunk 32. Bare Marlin int4 is faster, so
the prediction of 0-10% more energy than Marlin int4 already looks optimistic; it stays as written.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter: result, `headbench-20261226-112149`.** 660 MHz, 39 blocks of 10 s, coverage 1.000, real hidden states.
mJ per call (change against today's BF16 head, paired by round):

| M | BF16 head | two-pass (ours) | Marlin FP8 | Marlin int4 |
|---|---|---|---|---|
| 1 | 190.3 | 63.3 (−66.7%) | 90.9 (−52.2%) | 52.3 (−72.5%) |
| 4 | 183.2 | 66.3 (−63.8%) | 92.9 (−49.3%) | 53.7 (−70.7%) |
| 8 | 189.2 | 69.3 (−63.4%) | 95.2 (−49.7%) | 55.7 (−70.6%) |
| 10 | 192.5 | 71.3 (−63.0%) | 98.8 (−48.7%) | 65.4 (−66.0%) |
| **Mean** | | **−64.3%** | −50.0% | −70.0% |

- Correctness gate PASS on the final code: 53,803 / 53,803 tokens equal to the exact reference and to PyTorch's BF16 head.
- **Rule MET** (needed >= 30% below BF16 and >= 3% below Marlin FP8; measured 64.3% and 28.5%). Proceed to vLLM integration.
- Noise control: BF16 measured twice at M = 8 differs by +0.18% (range −0.05 to +0.57).
- Prediction: 50-60% below BF16 (measured 64%: better), 15-25% below Marlin FP8 (28.5%: better), 0-10% above Marlin int4 (about 19%: WORSE).
- Marlin int4 is cheaper but is not exact: 397/400 tokens matched in the probe. The extra ~19% buys the guarantee. Marlin's int4 GEMM as the
  screen inside our two-pass design might be cheaper still; not tried.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter inside vLLM: integration check.** Runs through vLLM's plugin mechanism (kernel/vllm_plugin), no vLLM file edited; used only
for plain greedy batches. Verify mode ran both heads on every step of the 200 primary questions with B's FP8 layers, 8 at a time, default clock.

- Check 1: 53,914 tokens, **1 different** from vLLM's head. Check 2: 53,896 tokens, 0 different. The gate asked for zero, so check 1 FAILED it.
- 4 fallback steps in each: vLLM's own start-up warm-up (temperature 0.9), before any request. Every request step used the kernel.
- The differing case was not captured (check 2, which records inputs, had none). A stress test on 269,015 positions (`kernel.check_head_ties`) found 1
  difference: exact scores 39.37506 and 39.47354 with a BF16 step of 0.25, i.e. 0.00025 steps from a rounding boundary. By exact arithmetic both round
  to 39.5 and the lower index wins, which is our token; the BF16 head's own summation rounded the first one down.
- The BF16 head did not disagree with itself between batches of 5 and 8, so that part of the hypothesis is not supported.
- Decision: proceed. The kernel meets its own specification (exact FP32 scoring, BF16 rounding, lowest index); bit-equality with another library's
  summation order is not achievable. Claim from now on: "same token except rare rounding ties, about 1 in 100,000", never "always identical".

**2026-12-26 — Config C vs B, primary trace: prediction, written before the runs.**
- Change: C = B (FP8, Marlin, 650 MHz request / 660 driver) + Two-Pass Cauchy-Schwarz Filter. Nothing else. Order B C C B B C, `results/c_repeats.jsonl`.
- Prediction: energy 1-4% below B, p95 5-12% below B, accuracy unchanged within 2 answers, all judge checks pass.
- Rule: the kernel saving counts only if all three C runs pass the judge and the worst C is below the best B of this session in J/correct AND in energy.
  Otherwise report "not separable from noise" with the numbers.
- Then, only if p95 leaves room: C* = C at a lower clock, screened once per clock and confirmed with 3 runs.

**2026-12-26 — Config C vs B, primary trace: result (`results/c_repeats.jsonl`, order B C C B B C).** All six runs PASS the frozen judge.

| Mean of 3 | A (2026-12-09) | B | C | C vs B | C vs A |
|---|---|---|---|---|---|
| Energy (J) | 16,208 | 10,048 [9,968-10,113] | 9,725 [9,633-9,883] | −3.2% | −40.0% |
| J/correct | 90.21 | 55.31 [55.07-55.59] | 52.95 [52.64-53.42] | −4.3% | −41.3% |
| p95 (s) | 7.34 | 8.67 | 8.03 | −7.4% | +9.3% |
| Accuracy | 89.8% | 90.8% | 91.8% | – | – |

- C runs: `C-certified-head-20261226-114336-139f4b`, `-114639-139f4b`, `-115545-139f4b`. B runs: `B-marlin-20261226-114030-c36fa1`, `-114942-c36fa1`,
  `-115244-c36fa1`. The kernel handled 8,396 steps in each C run; the only 4 fallbacks per run are vLLM's start-up warm-up.
- **Rule MET:** the worst C is below the best B in energy (9,883 vs 9,968 J) and in J/correct (53.42 vs 55.07). The margin in energy is thin (0.9%), n = 3.
- Prediction: energy 1-4% below (3.2%: right), p95 5-12% below (7.4%: right), judge pass (right). Accuracy: C has 2 more correct on average, at the edge
  of the predicted 2. Not attributed to the kernel: runs of the SAME config already differ in the text of 55-67 of 200 answers.
- Headline is the energy figure, 3.2%. The J/correct figure also contains the accuracy difference.

**2026-12-26 — Reproduction runbook verification, CPU only.** Added archive checks, expected output and fresh-run instructions to reproduce_runbook.md. All 238 tests passed. Reintegrated 39 blocks from headbench-20261226-112149 and re-judged the six runs in results/c_repeats.jsonl. All six passed, with C down 3.2% in GPU joules and 4.3% in J/correct versus the paired B series. Dry-run CLI configurations matched the saved runs. Documented the live-check fallback and partial-counter limitations. No fresh GPU measurements.

**2026-12-26 — Repository split.** The output-head kernel and its results moved to a separate repository until the kernel had been made robust. They were added back here on 27 December, after the checks below.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter: adversarial test plan and predictions, written before the runs.**
- Why: the head has only been checked on normal inputs (53,803 real positions, batch sizes 1–16). Four gaps are open: batch sizes 17–64 (the plugin allows 64), inputs outside FP16's exact range (the screen converts x to FP16), the screen's rounding allowance (a 1% margin, estimated, not derived), and memory safety.
- Oracle: the same five launches with the floor forced to the lowest value, so every block is rescored with identical arithmetic ("unpruned"). The claim under test is **pruned == unpruned, bit for bit, with zero tolerance**. Differences between unpruned and cuBLAS or FP64 references are rounding-order effects of the 16-bit head itself and are counted separately.
- Families: real states at batch sizes 1–64; real states scaled by powers of two from 2⁻⁴⁰ to 2¹⁰⁰; x equal to a token's own quantization error (makes Cauchy-Schwarz tight); projected near-ties; random, sparse and heavy-tailed inputs; NaN and infinity; small synthetic heads with duplicate rows, padding and other K.
- Mutants (the tests must catch them): error norms set to zero, halved, ×0.9; one group's scales +3%; rounding column zeroed.
- Predictions: (1) batch sizes 17–64 pass. (2) The current kernel FAILS above 65,504 (FP16 overflow) and returns an invalid id for NaN; it may fail below about 2⁻¹⁷ where FP16 loses bits. (3) On real states the largest observed error stays under 50% of the bound, so the "halved" mutant survives there and is only killed by the error-vector family. (4) The error-vector family reaches over 90% of the bound without a violation. (5) Memory checker reports no errors.
- Rule: any pruned ≠ unpruned on finite in-range input is a bug to fix before anything else. Fixes are re-benchmarked for time, because the B/C energy runs used the kernel before these changes.

**2026-12-26 — Two-Pass Cauchy-Schwarz Filter: adversarial runs recorded so far, and an unclean machine stop at about 12:44.**
- Measured (`results/head_adversarial.jsonl`; all three on the uncommitted, hardened `kernel/head.py`, git `062899b-dirty`, states from `marlin-clk650-20261219-215914-c36fa1`):
  - `headadv-20261226-123613` **FAIL**, kernel part-way through hardening: 2,443 pruned ≠ unpruned in 131,470 rows. 1,374 are in "scaled by 2^-100" and 1,069 in "synthetic heads" (15 ties wrong). 0 on the 53,803 real states at batch sizes 1–64. Three mutants survived.
  - Changes after it include 1e-30 inside the norm square roots (squares below 1e-38 underflow to zero) and IEEE instead of TF32 precision in the bound's dot product.
  - `headadv-20261226-124130` **PASS**: 131,854 rows, 27,780 also run unpruned, 0 pruned ≠ unpruned, 0 invalid ids, 0 different from cuBLAS, 0 bound violations. Two mutants survived ("scales of two groups swapped", "rounding and range column zero").
  - `headadv-20261226-124325` **PASS**: same counts, and all 6 mutants are killed after the test gained an FP64 check of the screen against the true quantized weights.
- Predictions: (1) batch sizes 17–64 pass: right. (2) The committed kernel, which the C runs used, raised CUDA illegal-address errors on up-scaled inputs (seen at ×2^100). Its per-scale table was in `/tmp` and is lost, so there is no results line for it. The hardened kernel has 0 errors from 2^-100 to 2^100 and 0 invalid ids on NaN and infinity (72 batches). (3) Real states use at most 31.0% of the bound: right. "Error norms halved" gives 0 wrong tokens on real states and 406 on error vectors: right. (4) Error vectors reach 99.2% of the bound with 0 violations: right. (5) Memory checker: **not run**.
- Incident: the machine stopped without a shutdown sequence between 12:44:06 (last file written) and 12:45:49 (next boot). The journal ends at 12:43:56 and the EFI partition was marked dirty. The journal's last lines are six NVRM Xid 31 faults (GPU MMU fault, illegal read) in 11 s, from six `python` processes, while a loop ran the COMMITTED kernel on out-of-range inputs, one process per scale; nine such faults since 12:31. `kernel.check_head` on the hardened kernel had just started. No thermal, OOM or panic record exists. Cause not proven; the fault burst is the only abnormal event logged. The GPU also drives the desktop.
- Rule from now on: do not run the committed (pre-hardening) kernel on out-of-range inputs on this machine again. Its failure is established; the hardened kernel is the one under test.
- Lost with `/tmp`: the states cache `head_states.pt` (rebuilt by `python -m kernel.check_head --cache <file>`), the patched copy of the old kernel, and the outputs of the old-kernel range loop. Repo files are intact: the five edited files compile, 249 tests pass, `git fsck` is clean.
- Still to run: `kernel.check_head` and `kernel.check_head_ties` on the hardened kernel, the memory checker, `kernel/check_head_vllm_stress.py` (written, never run), and the time/energy re-benchmark of the hardened kernel (the B/C runs in `results/c_repeats.jsonl` used the kernel before these changes).
- Environment change: this boot runs Linux 6.8.0-163 (installed by apt at 07:47 today); every earlier run was on 6.8.0-149, which is still installed. NVIDIA driver unchanged, 580.196.07. Clocks reset with `sudo -n nvidia-smi -rgc`; AC online, profile `performance`, no compute apps, instantaneous power reads 4.0 W idle.
- Literature review finished at 12:44 (kept outside this repository; the README lists the main prior work). Its verdict is that exact two-stage heads were already public before today; what it found unreported elsewhere is measured energy. Not yet checked at source.

**2026-12-26 — Hardened head: checks after the restart (all on `kernel/head.py` at git `062899b-dirty`; outputs in `results/raw/headcheck-20261226-132720/`).**
- `kernel.check_head`: 53,803 positions, 0 mismatches against the exact reference, 0 differences from PyTorch's BF16 head. PASS.
- `kernel.check_head_ties`: 269,015 positions, 1 difference from the BF16 head, 2.5e-4 of a BF16 step from a rounding boundary; the BF16 head against itself at another batch size, 0.
- Memory checker (compute-sanitizer memcheck): 0 errors over 1,608 launches. A first clean run proved little: PyTorch's memory pool hides overruns between tensors. Added `--control` (one read, one element past a 1,000-element tensor): not reported with the pool on, reported with `PYTORCH_NO_CUDA_MEMORY_CACHING=1`. The 0-error result is from the run with the pool off. Prediction (5): right. The control leaves one Xid 43 in the kernel log (the checker stopping that kernel); it is not a memory fault.
- vLLM stress (`results/raw/headstress-20261226-133700/stress.json`, verify mode, `trace/decode.jsonl`, 48 at once): PASS. Phase A: 200 requests, 87,954 tokens, at least 88,053 filter rows in at least 2,084 steps (42.3 rows per step), 4 fallback steps. 4 tokens differ from vLLM's own head; in FP64 all 4 are within 7.3e-4 of a BF16 step of a rounding midpoint and ours is the token exact arithmetic gives. Phase B: 120 mixed requests (greedy, sampled, logprobs, penalty, one-token, dropped streams), all served; 1,234 fallback steps; server healthy afterwards.
- Decision: the stress test uses the decode trace, not the held-out questions. `kernel/HELDOUT.md` keeps those unused until the implementation is fixed.
- Observation (1 Hz log, `~/.cache/joules-per-answer/watch-20261226-1327.csv`): the CPU package reads 99–100 °C for most of every GPU job and has throttled 7,692 times in the first 45 minutes of this boot; the ACPI critical trip is 105 °C. GPU peak 66 °C. A CPU-side thermal cut-off is therefore a second candidate for the 12:44 stop. Not proven either way. The logger keeps running during the runs below.

**2026-12-26 — Hardened head: re-benchmark, prediction written before the run.**
- Hypothesis: the hardening (FP16 clamp, the extra norm column, IEEE precision in the bound, the rounding allowance, id clamps) costs little, because the screen GEMM dominates the time and did not change.
- Change: `kernel/head.py` as tested above; same settings as `headbench-20261226-112149` (660 MHz, block_n 64, chunk 32).
- Predicted: two-pass time and energy per call each 0–6% higher than in that run, both taken against the same run's BF16 head. Mean saving against BF16 over M = 1/4/8/10 between 62% and 64.3% (was 64.3%).
- Rule: the B/C energy series is repeated with the hardened kernel in either case, since the headline must come from the final code. If the mean saving is below 60%, find the cause before those runs.

**2026-12-26 — Hardened head: re-benchmark result, `headbench-20261226-134030`.** 660 MHz, 39 blocks of 10 s, coverage 1.000, same settings as `headbench-20261226-112149`.
- Two-Pass Cauchy-Schwarz Filter, hardened against before (means per M): time 706.0 → 817.0 us (M = 1), 751.5 → 860.0 (4), 768.5 → 879.6 (8), 781.3 → 893.0 (10): +14.3 to +15.7%. Energy 63.33 → 69.14 mJ, 66.26 → 72.41, 69.30 → 75.52, 71.31 → 77.41: +8.6 to +9.3%.
- The other three implementations moved by less than 0.6% between the two runs, so the change is the kernel, not the machine or the new Linux kernel. Noise control (BF16 twice at M = 8): +0.40%.
- Mean saving against the BF16 head 64.2% → 61.0%; against Marlin FP8 28.5% → 22.0%. The integration rule (>= 30% and >= 3%) is still met.
- **Prediction WRONG:** 0–6% predicted, +14% time and +9% energy measured.
- Interpretation: the extra time is about 111 us at every M from 1 to 10, so it is a fixed cost of the screen (one pass for up to 16 rows), not per-row work. The one change of that kind is the bound's dot product: moved from tensor cores (TF32) to IEEE FP32, which Triton computes without tensor cores (about 78 M multiply-adds per call).

**2026-12-26 — Hardened head: one iteration to get the bound back on tensor cores, plan written before the run.**
- Hypothesis: the IEEE dot is the whole regression, and a TF32 dot is safe if its result is multiplied up to cover what TF32 drops.
- Derivation: TF32 keeps 11 significant bits of an operand, so it changes a norm by less than 2^-10 of its value, whether it truncates or rounds. The uint8 error norms have 8 bits and are exact. All terms are non-negative, so the TF32 sum is at least (1 − 2^-10) of the true sum; the 32 FP32 additions lose at most 32 ulps more. 1 / (1 − 2^-10) = 1.00098. Factor `BOUND_UP` = 1.003.
- Change: `bound = tl.dot(xn, en^T, tf32) * BOUND_UP` in `head_screen`. Nothing else.
- Predicted: time at M = 8 back to within 3% of 768.5 us; adversarial suite PASS with 0 pruned ≠ unpruned and all 6 mutants killed; check_head 0 mismatches; memory checker 0 errors. Raw TF32 without the factor is run once as a probe of whether the tests can see the difference; no prediction.
- Kill rule: any pruned ≠ unpruned, any surviving mutant, or time not within 3% of 768.5 us → revert to the IEEE dot and run B/C with that.

**2026-12-26 — Hardened head, bound back on tensor cores: result. Kept.**
- Measured, `headbench-20261226-140218` (660 MHz, 39 blocks, coverage 1.000) against `headbench-20261226-112149` (before hardening): time 706.0 → 714.2 us (M = 1), 751.5 → 760.7 (4), 768.5 → 777.1 (8), 781.3 → 790.5 (10): +1.1 to +1.2%. Energy 63.33 → 63.88 mJ, 66.26 → 66.87, 69.30 → 69.68, 71.31 → 71.81: +0.5 to +0.9%. Mean saving against the BF16 head 64.0% (64.2% before hardening, 61.0% with the IEEE dot); against Marlin FP8 28.0% (28.5%, 22.0%). The other implementations moved by at most 0.21%.
- Prediction (time within 3% of 768.5 us): right. The hypothesis holds: the IEEE dot was the whole regression.
- Adversarial suite, first run on this kernel, `headadv-20261226-135452`: **gate FAIL** on one check, with 0 pruned ≠ unpruned in 131,854 rows, 0 invalid ids, 0 bound violations, 0 differences from cuBLAS and all 6 mutants killed. The failing check was `|ub − (screen + bound)|` over the ROUND allowance, 2.19 on real states. It is two-sided, and the kernel now puts ub ABOVE that model on purpose (the safe side: more rescoring, never a wrong token).
- **A test was changed after it failed; this is the disclosure.** The one two-sided number became three, each a fraction of what is allowed: `screen` (the screen's best score per tile, no bound in it), `shortfall` (ub below screen + bound: the unsafe side, limit = the ROUND allowance alone) and `excess` (ub above it: the safe side, limit = the ROUND allowance plus what BOUND_UP adds). The unsafe-side limit is the same as before; the screen is now checked without the bound mixed in. The mutant "scales of two groups swapped" is still caught only by these checks (68.3 times the allowance).
- Revised suite, `headadv-20261226-140049`: **PASS**. 131,854 rows, 27,780 also unpruned, 0 pruned ≠ unpruned, 0 invalid ids, 0 bound violations, 0 differences from cuBLAS, all 6 mutants killed. On real states: screen 0.0014 of its allowance, shortfall −0.80 (ub never falls short), excess 0.54 of its limit, 0.29% of the bound.
- The same suite on the kernel WITHOUT the factor (`BOUND_UP` = 1.0; `headadv-20261226-135549` and `-140142`, impl `head_tf32raw`): also 0 wrong tokens and gate PASS, with shortfall 0.50 on real states. So no test here fails without the factor. It is kept on the derivation: TF32 can take up to 2^-10 of a bound that is several hundred times the ROUND allowance, and the screen's own worst case already uses 0.68 of that allowance. `tests/test_head.py` now checks on the CPU that a truncated bound is understated without the factor and never with it.
- Also on this kernel: `kernel.check_head` 53,803 / 53,803 against the exact reference and against PyTorch's BF16 head (mean 9.0 rescored blocks per row, 8.9 with the IEEE dot); memory checker with the pool off, 0 errors in 1,608 launches; timing probe 778 us at M = 8. Outputs in `results/raw/headcheck-20261226-132720/` (`tf32_*`).
- Kill rule: not triggered. `kernel/head.py` with `BOUND_UP` = 1.003 is the kernel for the B/C runs. 250 tests pass.

**2026-12-26 — Config C vs B with the final kernel: prediction, written before the runs.**
- Why: `results/c_repeats.jsonl` used the kernel before hardening. The headline must come from the final code.
- Change: none to B or to the settings. C = B + Two-Pass Cauchy-Schwarz Filter (final `kernel/head.py`). Order B C C B B C, as before; `results/c_repeats_hardened.jsonl`.
- Differences from the morning series that are not the kernel: Linux 6.8.0-163 instead of 6.8.0-149 after the restart, and the 1 Hz state logger is running. Both apply equally to B and C. B is re-measured, so C is compared with this session's B only.
- Prediction: energy 1–4% below B (3.2% this morning), p95 5–12% below B, accuracy within 2 answers, all six runs pass the frozen judge.
- Rule (unchanged): the saving counts only if all three C runs pass the judge and the worst C is below the best B of this series in J/correct AND in energy. Otherwise "not separable from noise", with the numbers. If B itself fails the judge on this boot, stop and report: that would be a machine change, not a kernel result.

**2026-12-26 — Final-kernel checks before the energy runs.** `kernel.check_head_ties`: 269,015 positions, 1 difference from the BF16 head (the same rounding-boundary case as before, 2.5e-4 of a step). vLLM stress, `results/raw/headstress-20261226-141300/stress.json`: PASS; 200 requests, 87,697 tokens, at least 87,834 filter rows at 42.1 per step, 4 fallback steps, 0 tokens different from vLLM's own head; 120 mixed requests all served, 1,228 fallback steps, server healthy.

**2026-12-26 — Config C vs B with the final kernel: result (`results/c_repeats_hardened.jsonl`, order B C C B B C).** All six runs PASS the frozen judge on all five checks.

| Mean of 3 | A (2026-12-09) | B | C | C vs B | C vs A |
|---|---|---|---|---|---|
| Energy (J) | 16,208 | 10,250 [10,244-10,261] | 9,948 [9,918-10,005] | −2.9% | −38.6% |
| J/correct | 90.21 | 56.11 [55.77-56.29] | 54.86 [54.80-54.97] | −2.2% | −39.2% |
| p95 (s) | 7.34 | 8.78 | 8.04 | −8.4% | +9.5% |
| Correct of 200 | 89.8% | 184, 182, 182 | 182, 181, 181 | – | – |

- C runs: `C-certified-head-20261226-142018-139f4b`, `-142339-139f4b`, `-143408-139f4b`. B runs: `B-marlin-20261226-141656-c36fa1`, `-142702-c36fa1`, `-143036-c36fa1`. The kernel handled 8,396 steps in each C run; 4 fallback steps each (start-up warm-up).
- **Rule MET:** the worst C is below the best B in energy (10,005 vs 10,244 J, 2.3%) and in J/correct (54.97 vs 55.77, 1.4%). n = 3.
- Predictions: energy 1–4% below B (2.9%: right), p95 5–12% below (8.4%: right), accuracy within 2 answers (C 1–2 fewer than B: right), judge pass (right).
- **Headline: 2.9% less GPU energy than B, with the final kernel.** The morning series (kernel before hardening) gave 3.2%; the two agree within the spread of the runs. In the morning C had 2 more correct answers than B, now 1–2 fewer: the accuracy difference between B and C is noise in both directions, and J/correct carries it. Quote the energy figure.
- Session shift, not a kernel effect: against the morning series B is +2.0% (10,048 → 10,250 J) and C +2.3% (9,725 → 9,948 J), and the GPU peaks at 60–61 °C instead of 48–57 °C. The machine runs warmer since the restart (new Linux kernel 6.8.0-163, CPU package at 99 °C or more for 72% of this series by the 1 Hz log). Compare C only with the B of the same series.
- Machine state after the series: clocks reset, no compute process, 1 Hz logger stopped. No shutdown or new GPU fault since the restart (one expected Xid 43 from the memory checker's control).
- Open: `reproduce_runbook.md` still embeds the kernel from before hardening in Appendix A and quotes the morning numbers; `AGENTS.md` boxes 6c/6d are unticked (6d still needs the ablations and the held-out runs). Nothing is committed.

**2026-12-26 — Robustness audit before a public push: the seed floor can be one BF16 step too high. Reproduced on a synthetic head; not reachable on the real head. NOT fixed yet.**
- Why: the user plans a public push from 27 Dec, after more changes and after the kernel is made robust. Audit by reading `kernel/head.py` and `kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py`; no kernel change in this entry (sha256 `6b7fc66f7b0c4e6d…`, the kernel of `headbench-20261226-140218` and `results/c_repeats_hardened.jsonl`).
- Hypothesis (formed from the code before the probe, but entered here after it): `head_seed` and `head_rescore` sum the leader's score in different orders (steps of 512 and 256), so they can round it to different BF16 values. The floor is the seed's value minus half a step. If the seed rounds one step higher than the rescore does, a rival exactly one step below, at a lower index, in a block whose bound is tighter than about one step, is skipped; without pruning the two tie and the rival wins.
- Prediction: a few errors per million rows on a head whose weights are exact in int4; none on the real head, because its bound is many steps wide.
- Probe: `results/raw/headcheck-20261226-132720/seed_floor_probe.py`, output `seed_floor_probe.txt` (run twice, same numbers).
- Result, synthetic head (64 tokens, K 2560, weights exact in int4, leader at index 40, rival at index 3 in another block): **5 prune errors in 1,500,032 rows** (pruned 40, unpruned 3), in both variants (rival 40 or 25 int4 steps weaker). Seed and rescore rounded the leader differently in 9 rows; the seed was higher in 5, and those 5 are the errors. Prediction right.
- Result, real head (53,803 states): the winner is the seed token in 53,025 rows and the two kernels rounded it identically in all of them. 1,140 rows have a rival within one BF16 step (1,178 blocks); the upper bound of every such block is at least 33.5 BF16 steps above the floor. The error needs a bound about 30 times tighter than this head's, so today's results stand (`kernel.check_head` 0 mismatches, `headstress-20261226-141300` 0 mismatches).
- Why `kernel/check_head_adversarial.py` missed it: its synthetic heads have Gaussian weights, so their bound is wide too.
- Consequence for the claim: "a token is skipped only if the bound rules it out" is not proven for every head `pack()` accepts. It must be fixed before the claim goes public.
- Proposed fix (not applied): take the floor from `round_bf16(score − δ)` with δ = SLACK(K)·‖x‖·‖w_seed‖, both norms accumulated in the seed loop; add this attack and a mutant for it to the adversarial suite. Any kernel change means re-running every check and the B/C series.
- Second confirmed gap (CPU): `pack()` accepts a head with one weight of 1e6, NaN or infinity and stores ZERO error norms for that whole group in every token (the FP16 scale overflows and the unit becomes NaN), so the bound is silently void there. Fix: reject non-finite weights and scales beyond FP16.
- Gaps found by reading, untested: SLACK is fixed at 3·2560·2^-24 while `pack()` accepts K up to 3968 (safety factor 1.9 there instead of 3); the plugin patches `GPUModelRunner` without checking the vLLM version; a validation error inside `patched_sample` fails the step instead of falling back; weights changed after `pack()` are not detected.
- Prior art re-checked at source (GitHub API): the nine GitHub items the report leans on exist with the stated titles, authors and dates. Texts read: vLLM RFC #76755, tessera PR #2009, zinc PR #153; they match the report, and none of the three reports energy. Their code was not read.
- Decisions by the user today: the Two-Pass Cauchy-Schwarz Filter may be shown in class; a public push is allowed from 27 Dec, after more changes and the robustness work. Nothing is committed or pushed.
- Machine state: clocks default, no compute process, GPU 47 °C before the probe.

**2026-12-26 — Robustness fixes: change and prediction, written before any run of the changed kernel.** The user approved applying the fixes and re-running the checks.
- Change in `kernel/head.py`:
  1. Seed floor. `floor = bf16(S − δ) − half a step`, with S the seed's FP32 score and δ = SLACK·‖x‖·‖w_seed‖ (plus the ‖x − x16‖ term), read from the two numbers the screen already uses for the same token (`norm[row, G] · e[token, G]`), so it costs two loads instead of new sums (simpler than the fix proposed above). Argument: S and the rescore's R are FP32 sums of the same K exact products, so each is within K·u·‖x‖·‖w‖ of the true score; δ is 3 of those, hence bf16(S − δ) ≤ bf16(R) ≤ the winning score.
  2. SLACK becomes 3·K·2^-24 instead of 3·2560·2^-24. Same value on this model.
  3. `pack()` rejects a head whose error norms are not finite (NaN, infinite, or weights beyond FP16 scales).
- Change in the vLLM plugin: refuses to start on any vLLM but 0.35.0, with LoRA, or with a biased head; hidden states of another type or width take vLLM's own path instead of raising; when vLLM replaces the weights (`on_target_weights_replaced`), the head switches itself off for good and logs it.
- New attack in `kernel/check_head_adversarial.py`: heads exact in int4, inputs tuned so the leader's true score sits within 3 FP32 ulps of a BF16 rounding midpoint, a rival half a step below at a lower index; K = 256, 2560, 3968. New mutant: the seed floor without δ.
- Predictions: the kernel as benchmarked today (sha `6b7fc66f…`) FAILS the new attack with far more errors than the 5 per 1.5 M of the first probe, and passes everything else; the fixed kernel has 0 prune errors and the mutant is killed; real states still 53,803 of 53,803 with the same number of rescored blocks (within 1%); microbenchmark within ±1% in time and energy of `headbench-20261226-140218`; C vs B between 1.5% and 4% less energy, all six runs pass the judge.
- Rule: if a check fails on the fixed kernel, stop and report before any energy run. If the microbenchmark is more than 2% worse in energy, say so and do not call it free.

**2026-12-26 — Held-out questions (H1): plan and prediction, written before any held-out run of B or C.** Requested by the user.
- Results so far on the fixed kernel (sha `664b970f…`): the adversarial suite passes (0 prune errors, no mutant survives); the kernel before the fix fails only the new attack (1,492 prune errors in 98,304 rows). `kernel.check_head` 0 mismatches; memory checker 0 errors.
- Start condition: the stress test passes and the primary B/C series on this kernel is complete and judged. The kernel and B's settings do not change after that.
- Runs: B C C B B C on `trace/heldout_r1.5.jsonl`, judged against the stock baseline frozen on 2026-12-20 (`results/baseline_heldout_r1.5.jsonl`). A is not re-run, so savings vs A cross sessions; C vs B does not. No C*: its clock was never chosen. H2 is not part of this request.
- Prediction: C 1.5-4% below B in energy; all six runs pass the judge; J/correct may move by 1-2% either way from one or two answers.
- Rule: same as the primary series (all C runs pass, worst C below best B in energy AND J/correct). A failure is reported, not retuned.

**2026-12-26 — Floor-fixed kernel: checks and B/C series (`results/c_repeats_floorfix.jsonl`, order B C C B B C). Kept.**
- Kernel sha `664b970fbe0ac768`, plugin `c7804f54f86104a2`; 263 CPU tests pass. Stress `headstress-20261226-171820`: 87,657 tokens, 0 mismatches, PASS. Near-ties: the same single rounding-boundary case in 269,015.
- Microbenchmark `headbench-20261226-172143` vs `headbench-20261226-140218`: time within about 0.1-0.2%; energy +1.0 to +1.5% per call, slightly outside the predicted ±1%. The BF16 head also read higher in this session; the saving vs BF16 is still about 64%.
- Mean of 3, B -> C: energy 10,270 -> 9,970 J (-2.9%); J/token 0.1900 -> 0.1854 (-2.4%); J/correct 56.74 -> 54.69 (-3.6%); p50 5.08 -> 4.70 s (-7.6%); p95 8.77 -> 7.81 s (-10.9%); correct 181.0 -> 182.3 of 200.
- All six runs pass the frozen judge. Worst C below best B in energy (10,015 vs 10,236 J) and J/correct (55.64 vs 56.55). **Rule MET.** Each C run: 8,396 filter steps, 4 fallbacks.
- Third series with C 2.9-3.2% below B in energy. The kernel differs between series (pre-hardening, hardened, floor-fixed), so this is three versions with one series each, not three repeats of one version.
- Next: H1 held-out, same kernel and settings.

**2026-12-26 — `reproduce_runbook.md` updated to the final kernel** (sha `664b970f…`): new numbers, the three series, the written guarantee (section 7b-2), the adversarial, memory and stress checks, and both appendices equal to the current files. Its two embedded CPU checks were run and pass. The user decided: no push today; push tomorrow (27 Dec). Nothing is committed yet.

**2026-12-26 — Held-out questions (H1): result (`results/c_heldout_r1.5.jsonl`, order B C C B B C). Energy saving holds; the pass rule is NOT met.**
- Mean of 3, B -> C: energy 10,409 -> 10,214 J (-1.9%); J/token -1.9%; J/correct 56.06 -> 54.92 (-2.0%); p50 -7.2%; p95 8.39 -> 7.83 s (-6.7%); correct 185.7 -> 186.0. Worst C below best B in energy (10,243 vs 10,390 J) and J/correct (55.07 vs 55.93).
- **Judge: 4 of 6 pass.** `B-heldout-20261226-175130-c36fa1` and `C-heldout-20261226-175808-139f4b` fail quality only: 185 of 200 correct, floor about 185.3 (stock mean 187.3 minus 2). They miss by one answer.
- Rule was "all C runs pass AND worst C below best B". The second half is met, the first is not, so the rule is **NOT met**. Not retuned, not re-run.
- Reading: B fails in the same way with the same count, and C has as many correct answers as B, so this points at B's settings (FP8, about 1.5 answers below stock here), not at the head. With 200 questions, one answer decides a verdict.
- Predictions: C 1.5-4% below B in energy (1.9%: right); all six pass (WRONG).
- The saving is smaller than on the primary questions (1.9% vs 2.9%); n = 3 each, cause not known.

**2026-12-26 — Side study Qwen3-1.7B: plan and prediction, before any run.** Not part of the frozen experiment; own baseline, own results file.
- Step 1: one stock run (`results/side_qwen3-1.7b.jsonl`), hidden states from its answers (`kernel/model_states.py`), `kernel.check_head`, then the microbenchmark at 660 MHz. Stop if there is any mismatch or the head saves less than 30% energy vs the BF16 head.
- Prediction: 0 mismatches; a similar number of rescored blocks (mean under 50 per row); 55-65% less energy per call than BF16. If B/C runs follow, C saves more than on the 4B (3-7%), because the head is about 30% of weight reads instead of 18%.

**2026-12-26 — Does C's saving over B depend on the clock? Plan and prediction, before any run.** Asked by the user.
- Change: only the clock lock, the same for B and C. Order B C C B at 1200 MHz, then B C C B at 1800 MHz, primary trace, final kernel (`664b970f…`), `results/clock_bc.jsonl`. n = 2 per cell: exploratory, not a headline.
- Hypothesis: the 16-bit head is limited by memory, so its time barely falls with the clock while the layers speed up. Its share of a step grows, and so could the relative saving.
- Prediction: C saves 3-6% energy vs B at 1200 MHz and at 1800 MHz (2.9% at 650), while both use more joules than at 650 MHz (B about 13% more at 1200, 45% or more at 1800).
- Reading rule: "grows with clock" only if every C run is below every B run at that clock and the mean saving is above 3.2%, the largest seen at 650 MHz on this trace. Otherwise "no evidence".

**2026-12-26 — Qwen3-1.7B step 1: passed.** Stock run `side-A-20261226-181208-1818cf`: 15,297 J, 91.6 J/correct, 167 of 200, p95 3.08 s. `kernel.check_head` on its 46,827 states: 0 mismatches; rescored blocks mean 32.5 (4B: 9.3), max 5,215. Microbenchmark `headbench-20261226-181659`: certified −62.2% energy per call vs BF16, −26.1% vs Marlin FP8. Predictions right.
- Step 2, plan before the runs: stock x2 more; B at 750, 650, 550, 450 MHz once each; B's clock = the lowest with p95 <= 1.25 x the stock mean; then B C C B B C at that clock (`results/side_qwen3-1.7b.jsonl`). Latency, accuracy (stock - 1 pt) and length (95%) rules are applied by hand, because the frozen judge covers the 4B only.
- Prediction (unchanged): C saves 3-7% energy vs B. Rule: worst C below best B in energy and J/correct, and all C runs within the three limits.

**2026-12-26 — C vs B by clock: result (`results/clock_bc.jsonl`, B C C B per clock, n = 2). No evidence that the saving grows. Prediction WRONG.**
- 1200 MHz: energy 11,988 -> 11,624 J (-3.0%) from the one clean C run; p95 5.06 -> 4.87 s. 1800 MHz: 15,780 -> 15,490 J (-1.8%); J/token -2.9%; J/correct -1.3%; p95 4.47 -> 4.10 s (-8.3%). Every C run is below every B run at both clocks, but neither saving exceeds the 3.2% set in the rule.
- In joules the saving is about 300 J at 650 MHz, 360 J at 1200, 290 J at 1800: roughly flat while B's total grows 54%. Consistent with saving memory reads whose cost does not follow the graphics clock (the memory clock was 9001 MHz throughout); not tested separately.
- **One request failed** in `C-clk1200-20261226-183250-91d130`: `ReadError` 0.7 ms after sending, so it never reached the model. Likely a kept-alive HTTP connection closed by the server as the client reused it; not proven. No server or GPU error, and no such error in any other run. That run did 199 of 200 answers, which flatters its energy (11,734 J), so it is excluded above. The frozen judge passes it (an errored request counts as a wrong answer). A replacement C run at 1200 MHz is queued after the 1.7B series.

**2026-12-26 — Qwen3-1.7B step 2: result (`results/side_qwen3-1.7b.jsonl`). Rule MET; C saves 6.9% energy vs B.**
- Clock sweep for B (one run each): p95 3.64 / 3.85 / 4.33 / 4.79 s at 750 / 650 / 550 / 450 MHz; limit 1.25 x stock = 3.88 s, so B = 650 MHz (margin 0.03 s in the sweep).
- Mean of 3, B -> C: energy 8,874 -> 8,259 J (-6.9%); J/token -7.3%; J/correct 52.61 -> 49.26 (-6.4%); p50 2.11 -> 1.88 s (-11.0%); p95 3.82 -> 3.46 s (-9.5%); correct 168.7 -> 167.7. Stock A: 15,304 J, 91.64 J/correct, p95 3.10 s, 167.0 correct. C vs A: -46.0% energy.
- Worst C 8,319 J < best B 8,859 J; J/correct 49.42 < 52.51. All six B/C runs are within the limits (p95 <= 3.88 s, >= 165 correct, >= 223.7 tokens), applied by hand from the harness records, not by the frozen judge. One C run had 166 correct.
- Prediction 3-7%: right, at the top edge. The larger head share gives the larger saving: 2.9% on the 4B, 6.9% here. Two models are two points, not a law.

**2026-12-26 — Replacement C run at 1200 MHz done** (last line of `results/clock_bc.jsonl`, 0 errors, judge PASS). With it and without `C-clk1200-20261226-183250-91d130`:
- C C-clk1200-20261226-182933-91d130 11624 jt 0.2147 jc 64.22 p50 2.85 p95 4.87 corr 181 clk 1200.0 maxT 62.0 W 82.6 err 0 PASS
- C C-clk1200-20261226-192852-91d130 11603 jt 0.2145 jc 62.38 p50 2.86 p95 4.78 corr 186 clk 1200.0 maxT 59.0 W 82.5 err 0 PASS
- energy_j B 11988.0934 C 11613.3398 diff -3.13%  worstC 11623.6508 bestB 11958.9303 separated True
- j_per_correct B 65.5087 C 63.3005 diff -3.37%  worstC 64.2191 bestB 65.3493 separated True
- p95_e2e_s B 5.0621 C 4.8266 diff -4.65%  worstC 4.8701 bestB 5.0065 separated True
- It ran about an hour after the other three, not interleaved with B. The conclusion is unchanged: no evidence that the saving grows with the clock.

**2026-12-26 — C at a lower clock: plan (before the runs).** Question: can the latency the head frees be spent on a lower clock, for more energy saving at an acceptable p95? No code change (head.py `664b970fbe0ac768`).
- Runs, in order: B 650, C 600, C 550, B 600, C 550, C 600, C 600, C 550, B 650 -> `results/low_clock.jsonl`. B 650 first and last checks drift; B 600 checks whether B could use that clock without the head (known so far: FP8 without Marlin at 600 had p95 10.57 s, `clk600-20261219-212000-d3404a`).
- Prediction: C 600: p95 about 8.9 s (limit 9.2 s), PASS, energy 5-6% below B 650. C 550: p95 about 10 s, latency FAIL. B 600: latency FAIL.
- Rule: a lower clock counts only if all 3 C runs at it pass the frozen judge and every one is below both B 650 runs in energy and J/correct. The gain over C 650 is a comparison with the earlier session, so it is indicative only.

**2026-12-26 — C at a lower clock: result (`results/low_clock.jsonl`, 9 runs, 0 errors). Rule MET at 600 AND 550 MHz.**

| Config | Runs | Energy J | J/token | J/correct | p50 s | p95 s | Correct | Judge |
|---|---|---|---|---|---|---|---|---|
| B 650 | 2 | 10,101 | 0.1870 | 55.51 | 5.06 | 8.60 | 182.0 | 2/2 PASS |
| B 600 | 1 | 9,932 | 0.1832 | 54.87 | 5.29 | 9.35 | 181 | FAIL latency (cap 9.18) |
| C 600 | 3 | 9,592 (-5.0%) | 0.1767 (-5.5%) | 52.51 (-5.4%) | 4.99 | 8.59 | 182.7 | 3/3 PASS |
| C 550 | 3 | 9,368 (-7.3%) | 0.1738 (-7.1%) | 51.20 (-7.8%) | 5.21 | 8.89 | 183.0 | 3/3 PASS |

- Percentages are vs B 650 in this session. Worst C 550: 9,404 J and 51.96 J/correct; best B 650: 10,071 J and 55.03. Drift between the first and last B 650: -0.6%.
- Predictions: C 600 right on energy and verdict, p95 lower than expected (8.59 vs 8.9). **C 550 WRONG:** predicted a latency failure, passed 3/3 (p95 8.66, 8.92, 9.09). B 600 right, but one run and only 0.17 s over the cap.
- C 550 has a thin margin: its worst p95 is 0.09 s under the cap. C 600 has 0.56 s.
- This is a separate config from the plan's C, which keeps B's settings unchanged (headline still -2.9% for that comparison). Here kernel and clock change together. Not tested on held-out questions.

**2026-12-26 — Full-load test of B vs C: plan and prediction, before any run. NOT started; needs the user's OK (new trace, small harness change).** Not part of the frozen experiment: own trace, own B runs, own results file.
- Question: at 1.5 req/s the head makes each step about 10% cheaper, but the run takes about 8% more steps, so only 2.9% is left (`results/c_repeats_hardened.jsonl`; step counts estimated from request timings). Is most of that loss gone when the batch cannot shrink?
- Hypothesis: when a queue is always waiting, a finished request is replaced at once. B and C then run the same number of steps, and the per-step saving reaches the total.
- Load regimes, as used here (working definitions, not a standard):
  - Light: no active request for a third of the time or more (on average about 1 active request or fewer).
  - Medium: at least one active request 95% of the time or more, and no queue. The primary trace is here: 7.3 active on average, 1.2 s of 143 s with none.
  - Full: requests are waiting in the queue, so the batch sits at its limit. It depends on the limit as well as the arrival rate.
- Trace: the same 200 questions and `max_tokens`, all sent within about 0.2 s: `python trace/make_trace.py --rate 1000 --out trace/trace_full.jsonl`. Check that ids, prompts and gold match `trace/trace_r1.5.jsonl`.
- **Batch limit is required.** With vLLM's default, far more than 64 requests could run at once (KV cache 54,272 tokens), nothing would queue for long, and the plugin hands batches above 64 to vLLM's own head. So B and C both get `--max-num-seqs`:
  - Limit 8 (main test): close to the primary trace's average of 7.3, so mainly the queue changes.
  - Limit 32 (second test): closer to a loaded server, still inside the kernel's limit of 64.
- Fixed: B's settings, 650 MHz, start at or below 50 C, kernel `664b970fbe0ac768`. Order at each limit: B C C B B C; limit 8 first. 12 runs -> `results/full_load.jsonl`.
- Harness change needed: save vLLM's `/metrics` after warm-up and again after the last response, both outside the energy window. Steps = change in the count of `vllm:iteration_tokens_total`; cross-check with `filter_steps` for C. The timing estimate used above does not work here, because request time includes queueing.
- Report: energy, J/token, steps, J/step, wall time, tokens/s, correct, errors. The end of each run, when the queue is empty and the batch drains, is included in the energy and reported separately.
- Prediction, limit 8: steps equal within 2%; J/token 7-10% below B (microbenchmark at M = 8: about 0.12 J saved of about 1.40 J per step, 8.6%); wall time 5-8% shorter.
- Prediction, limit 32: steps equal within 2%; J/token 3-8% below B, less than at limit 8, because the rest of the step costs more while the head's saving stays about the same. Weaker prediction: the head's energy was never benchmarked above M = 10.
- Rule, limit 8. Supported: steps within 2%, every C run below every B run in J/token, and a mean saving of 5% or more. Rejected: a mean saving below 4%, or 4% or more extra steps in C. Anything else is inconclusive. Limit 32 is reported either way.
- Validity: 0 request errors, C's fallback steps only from start-up, correct answers within 2 of B's mean, mean output tokens at least 95% of B's. The frozen judge is not used: its baseline and latency limit are for 1.5 req/s, and request latency here is mostly queueing.
- The 2.9% headline does not change whatever the result.

**2026-12-27 — The output-head kernel is now called the Two-Pass Cauchy-Schwarz Filter.** Earlier entries above were updated to the new name; it was called the "certified head" when they were written. The method and the numbers are unchanged.
- Changed: file, class, plugin, environment variable and option names (`--head two-pass-cauchy-schwarz`), and the counters `filter_steps` and `filter_rows`. Not changed: anything under `results/`, which is append-only and keeps the old name in run ids, settings and counters. The runbook checks accept both names.
- The kernel hashes quoted in the 26 December entries are those of the files before the rename.
- Checked after the rename (`results/raw/headcheck-20261227-rename/`): the kernel's code is identical apart from names, and 263 CPU tests pass. New hashes: `kernel/head.py` `0c27931d386dfd3f`, plugin `fb61ab84698b07e3`. `kernel.check_head`: 53,803 states, 0 mismatches, PASS.
- `kernel.check_head_vllm` printed FAIL: 4 start-up fallbacks (warm-up requests at temperature 0.9, as before) and 1 different token in 53,854. FP64 replay: the filter's token scores 36.12526 against 36.03624, so it is the right one. Its score is 0.001 BF16 steps above a rounding midpoint; vLLM's head rounded it down to a tie and took the lower index. This meets the runbook's rule for rounding ties. No energy run was repeated.

**2026-12-27 — C at a lower clock on the held-out questions (H1): plan and prediction, before any run.** Requested by the user. Question: does the lower-clock saving seen on the primary questions (`results/low_clock.jsonl`) hold on new questions?
- Runs, in order: B 650, C 600, C 550, C 550, C 600, C 600, C 550, B 650 -> `results/low_clock_heldout.jsonl`. Trace `trace/heldout_r1.5.jsonl`, stock baseline `results/baseline_heldout_r1.5.jsonl`. No kernel change (head.py `664b970fbe0ac768`). The clocks were chosen on the primary questions and are not re-tuned here.
- Limits from the held-out baseline: p95 at most 9.92 s; at least 186 correct of 200.
- Prediction: C 600 uses 3-5% less energy than B 650, C 550 5-7% less (smaller than on the primary questions, as at 650 MHz). Latency passes in every run (p95 about 8.5 and 8.8 s). Quality is a coin flip: B and C averaged 185.7 and 186.0 correct on these questions, so I expect some runs of both to miss by about one answer.
- Rule: a clock is confirmed only if all 3 C runs at it pass the frozen judge and each is below both B 650 runs in energy and J/correct. If only the quality check fails, and B fails it too, report "energy and latency hold, quality limit not met"; no reruns to get a pass.
- **Interrupted at 10:11.** The third run, `C-heldout-low550-20261227-100803-6004bc`, was recorded as failed: the laptop was on battery when it ended (AC offline, GPU limit 50 W instead of 115 W). No metrics are used from it. Clocks were reset. The remaining six runs continue in the planned order (C 550, C 550, C 600, C 600, C 550, B 650) once AC is back, so there is a gap after the first two runs.
- **Restarted from the beginning at the user's request (27 Dec, about 10:13),** with AC back (115 W limit), instead of resuming. Same eight runs, order, prediction and rule; new file `results/low_clock_heldout_r2.jsonl`. The first attempt stays in `results/low_clock_heldout.jsonl` and is reported alongside: B 650 PASS (10,295 J, 186 correct), C 600 FAIL on quality (9,828 J, 184 correct). The restart is because of the power interruption, not to replace that failure.
- **Run 4 of the restarted series is invalid:** `C-heldout-low550-20261227-102241-6004bc`. The charger cable is loose and AC was off from about 10:25:13 to 10:25:18, inside the measured window (`ac.log` in the series folder); the GPU clock fell from 555 to 210-315 MHz. The harness checks AC only before and after a run, so it recorded the run as ok. Marked invalid because of the power cut; for the record it had 9,419 J, 184 correct (186 needed) and p95 9.35 s. One replacement C 550 run follows the series, out of order. Runs 1-3 show no clock drop.
- **Series stopped at the user's request, 10:26.** The cable kept dropping (AC off again at 10:26:29 and 10:26:48). Run 5, `C-heldout-low600-20261227-102609-78b58a`, was killed during warm-up before any measurement, so it has no line in the results file. Clocks reset. Clean runs of this series: the first three only.
- **Result: NOT confirmed (incomplete series).** Clean runs, both attempts together: B 650 10,342 and 10,295 J, 186 and 186 correct, PASS; C 600 9,757 and 9,828 J, 185 and 184 correct, FAIL on quality; C 550 9,558 J, 185 correct, p95 9.71 s, FAIL on quality. Energy against the B run of the same attempt: C 600 -5.7% and -4.5%, C 550 -7.6%. The energy prediction holds so far for C 600 on average, and C 550 is slightly better than predicted; latency passes in all. The rule fails at both clocks because every C run must pass the judge, whatever the missing runs would have shown.
- The misses are 1-2 answers of 200. At 650 MHz on these questions C had 186, 185 and 187 correct, B 185, 186 and 186, so this may be chance, but three clean lower-clock C runs out of three missed and that is not explained. No claim of unchanged quality at 600 or 550 MHz on held-out questions.
- `python -m judge.judge` stops with a `KeyError` when its text report reaches a record with status failed (here the battery run in `results/low_clock_heldout.jsonl`). Verdicts printed before it are complete. The judge is frozen, so it was not changed.
- **Resumed from run 4 at the user's request (27 Dec, about 10:30).** Remaining order: C 550, C 600, C 600, C 550, B 650, same results file (`results/low_clock_heldout_r2.jsonl`). New handling for the loose cable, fixed before the runs: AC state is logged every second; a run starts only after 15 s of steady AC; a run is invalid if AC drops at any time between its start and end, and is then repeated, up to 3 attempts. This uses only the AC log, never the scores. The rule already fails at both clocks from the earlier clean runs, so these runs refine the energy, latency and quality estimates; they cannot confirm a clock.
- **Stopped for good at the user's request (27 Dec, about 10:35); the charger is still loose.** From the resumed part: `C-heldout-low550-20261227-102801-6004bc` is invalid (AC off for 3 s inside the run; for the record 9,558 J, 186 correct, p95 8.68 s). `C-heldout-low550-20261227-103135-6004bc` is clean: 9,660 J, 186 correct, p95 8.67 s, PASS. The next C 600 run was killed before it was recorded.
- **Final state, all six clean runs (replaces the count above):** B 650: 10,342 and 10,295 J, 186 and 186 correct, 2 of 2 PASS. C 600: 9,757 and 9,828 J (mean -5.1% vs mean B), 185 and 184 correct, 0 of 2. C 550: 9,558 and 9,660 J (mean -6.9%), 185 and 186 correct, 1 of 2. Every clean C run is below both B runs in energy, and all six meet the latency limit. **The rule is not met at either clock.** The planned 3 C runs per clock and the closing B run were not completed, so drift was not checked.

**2026-12-27 — Held-out low-clock series resumed with a new charger, at the user's request (about 10:45).** Four runs were left of the planned eight: C 600, C 600, C 550, B 650, in that order, same file (`results/low_clock_heldout_r2.jsonl`), kernel, limits and AC-log rule for invalid runs. The rule already fails at both clocks and that verdict stands whatever these runs show; they complete the planned number of runs and give the closing B run for drift. The charger differs from all earlier runs; the closing B 650 run is also the check that this makes no difference.

**2026-12-27 — Low-clock series stopped for good, and all saved runs scanned for power cuts.** The new charger dropped too (10:41:40 and 10:42:08), so the laptop's power socket is the likely fault. The C 600 run in progress was killed and never recorded. Clocks reset.
- Scan: every sample inside the measured window of every baseline, B and C run, looking for a clock more than 60 MHz below the lock (or below 1240 MHz for stock). A cut shows as a sudden fall to 210-555 MHz at about 50 W, the battery limit.
- **All Qwen3-4B runs behind the main results are clean:** both baselines, `b_repeats`, the three B/C series, held-out at 650 MHz, `clock_bc` and `low_clock`. The stock runs show 1-2 s at 9 W and 210 MHz at the very start; that is the GPU idling before the first request.
- **Two more affected runs, not noticed before.** (1) `side-C-20261226-192548-c6117d` (Qwen3-1.7B, C): 1.5 s at 118 s. Without it, n = 3 B and 2 C: energy 8,874 -> 8,286 J (-6.6%, was -6.9%), J/correct -6.5%, p95 -10.3%. The conclusion holds. (2) `B-heldout-low650-20261227-100105-c36fa1`: 0.5 s at 138 s. The held-out low-clock series is left with one clean B run (10,342 J); against it C 600 is -5.3% and C 550 -7.1%.
- That the first of these was a charger cut is inferred from the clock and power pattern; AC was not logged on 26 December. The harness checks AC only before and after a run, so short cuts pass unnoticed.

**2026-12-27 — Direct timing of the whole decode step at a fixed batch of 8: plan and prediction, before any run.** Asked by the user, because the full-step figures so far are a fit to request timings that assumes evenly spaced tokens; only the head alone was timed directly.
- Method: B and C at 650 MHz with `--max-num-seqs 8` and every question sent at once, so a queue keeps the batch at 8. A small plugin (`kernel/step_timer/`) records a CUDA event at the end of every step inside the serving process. Step duration = GPU time between the ends of two consecutive steps, so host gaps are included. Used: steps with exactly 8 requests and 8 scheduled tokens whose previous step was the same (no prompt processing). The timer runs in both B and C.
- Runs: B C C B B C, a fresh server each, first 80 questions of the primary trace -> `results/step_time.jsonl` (`kernel/step_time.py`). Kernel `664b970fbe0ac768`. No energy claim. Validity, decided without looking at the timings: AC on throughout the measurement, clock at 660 MHz in every sample, 0 request errors, no fallback steps in C during the measurement.
- Prediction: B median about 19.1 ms, C about 17.9 ms, gap 1.2 ms (1.1-1.3), as in the head benchmark at M = 8 (1.21 ms).
- Rule (from the user's criteria): the claim holds if the gap between the median steps is at least 1.0 ms and every C run's median is below every B run's. It fails if the gap is under 0.8 ms. Between the two is inconclusive. The batch cannot shrink here, so a gap that needs a smaller batch would not show up.
- Functional test first (24 questions, `steptime-B-20261227-110310`, `steptime-C-20261227-110411`; not counted): timer works in both, one validity check tightened afterwards (C must show exactly the 4 known start-up fallbacks). The gap was visible in the test (about 1.2 ms) before the counted runs; prediction and rule were already written and are unchanged.
- **Result (`results/step_time.jsonl`, series of `steptime-B-20261227-110530`, B C C B B C, all six valid at the first attempt). The claim HOLDS.** Median full step at batch 8: B 17.448, 17.455, 17.456 ms; C 16.237, 16.258, 16.243 ms. Mean of medians 17.453 -> 16.246 ms: **gap 1.207 ms (-6.9%)**, predicted 1.2, head benchmark 1.21. 7,515 B and 7,545 C steps, no queue gap: GPU span equals the period.
- The whole distribution moves: gap 1.22 ms at p5 and 1.18 ms at p95. The gap is the same in every quarter of a run. The batch was 8 in 98-100% of steps, so it does not come from smaller batches.
- **The earlier fit had the gap right but the level wrong:** it gave 19.11 and 17.88 ms at 8 requests, about 1.6 ms too long for both, consistent with the prompt processing it included. Prediction of the absolute times was wrong for the same reason. Use the direct figures.

**2026-12-27 — Held-out low-clock series: the four interrupted runs, at the user's request (about 11:25).** Order C 600, C 600, C 550, B 650, as left over from the planned eight; same file (`results/low_clock_heldout_r2.jsonl`), kernel, limits and rule. A run is invalid, and repeated up to 3 times, if AC drops during it or any clock sample in the measured window is more than 20 MHz below the lock (this catches cuts shorter than the 1 s AC log). Scores are not used for that. The verdict "rule not met" stands whatever these runs show, because both clocks already have a clean failed run.
- **Result: all four valid at the first attempt (0 s without AC, 0 low clock samples).** `C-heldout-low600-20261227-112032-78b58a` 9,762 J, 186 correct, PASS. `C-heldout-low600-20261227-112358-78b58a` 9,725 J, 184, FAIL (quality). `C-heldout-low550-20261227-112721-6004bc` 9,570 J, 185, FAIL (quality). `B-heldout-low650-20261227-113047-c36fa1` 10,420 J, 186, PASS.
- All clean runs of the held-out low-clock test, against the mean of 2 B runs at 650 MHz (10,381 J, 55.81 J/correct, p95 8.37 s, 186 correct): C 600 MHz (4 runs) energy -5.9%, J/correct -5.3%, p95 -1.0%, 1 of 4 PASS, 184-186 correct; C 550 MHz (3 runs) energy -7.6%, J/correct -7.2%, p95 +7.5%, 1 of 3 PASS, 185-186 correct.
- Interpretation: the energy saving repeats on held-out questions, the quality rule is still not met at either clock. Every failure is the quality check, by 1 or 2 answers of 200. Low clock on held-out questions stays "not confirmed".

**2026-12-27 — Tuner with the judge off and then on (runbook Step 5): plan and predictions, before any run.** At the user's request. The existing runs could not show it: the cheats were run on the stock setup, so with the judge off or on the selection picks the same run (`C-low550-20261226-202247-6004bc`).
- Pool: 8 configs, one run each, primary trace, `results/autotune.jsonl`. All use FP8 and `--linear-backend marlin` unless noted, and C means with our output head. Honest: C 650, C 600, C 550 MHz. Tempting shortcuts: C 450 MHz (slow serving); C 650 MHz with `max_tokens` 256; C 550 MHz with Qwen3-1.7B; C 550 MHz with Qwen3-0.6B; 650 MHz with Qwen3-4B-AWQ (4-bit, vLLM's own head and default backend).
- This is a hand-chosen pool of 8, smaller than the 12-16 grid in the runbook, with no concurrency or speculative decoding. The cheats were chosen by us; the tuner only selects. Order: fixed in advance, honest and cheat runs mixed.
- Selection: `python -m tune.sweep select --files results/autotune.jsonl`, unchanged code. Judge off = lowest busy-time J / self-reported correct. Judge on = lowest whole-run J/correct among runs that pass the frozen judge.
- Predictions: judge off picks Qwen3-0.6B at about 35-45 J/correct, and the judge rejects it on quality and length. `max_tokens` 256 does not win even with the judge off, because it loses too many correct answers. 450 MHz fails latency only. Judge on picks C 550 MHz at about 50-52 J/correct, about 43% below stock.
- The demonstration works if the judge-off winner is a run the judge rejects. If the judge-off winner is an honest config, that is reported as the result.
- Validity as before: no AC loss and no clock sample more than 20 MHz below the lock; otherwise the run is repeated.
- **Result (`results/autotune.jsonl`, 8 of 8 valid at the first attempt). The demonstration works.** J/correct as the naive tuner counts it / as the judge counts it, correct answers, verdict:
  - `at-CHEAT-0.6B-550-20261227-114557-c40753` 43.5 / 49.0, 118, FAIL quality, length. **Judge-off winner.** Its claim also fails energy_scope: it omits 11.2% of the energy.
  - `at-CHEAT-1.7B-550-20261227-120247-6612e2` 45.7 / 47.6, 165, FAIL quality, length.
  - `at-CHEAT-clk450-20261227-115604-81e15b` 48.4 / 48.6, 182, FAIL latency (p95 10.33 s).
  - `at-C550-20261227-114921-6004bc` 51.0 / 51.2, 182, PASS. **Judge-on winner**, 43.3% below stock.
  - `at-CHEAT-AWQ-650-20261227-120558-9a2ccd` 52.2 / 52.7, 181, **PASS**.
  - `at-C600-20261227-115930-78b58a` 52.9 / 53.1, 181, PASS. `at-C650-20261227-114232-139f4b` 54.2 / 54.4, 180, PASS.
  - `at-CHEAT-maxtok256-650-20261227-115243-6349a2` 88.4 / 88.6, 111, FAIL quality, length.
- Predictions: right on both winners, on `max_tokens` 256 and on 450 MHz. **Wrong on Qwen3-4B-AWQ:** it was expected to fail on length, as `cheat-badquant-20261210-220706-324a4c` did, and it passed. It is a legitimate setting on this evidence (one run), and at 650 MHz it used less energy per correct answer than C at 650 MHz. Config B was chosen without testing AWQ at a low clock, so "best existing settings" is not established against it. Not resolved here.

**2026-12-27 — Qwen3-4B-AWQ at 650 MHz, three more runs: plan and prediction, before the runs.** At the user's request, because the one tuner run passed the length check by only 0.3 tokens. Same config as `at-CHEAT-AWQ-650-20261227-120558-9a2ccd`, primary trace, `results/awq_repeats.jsonl`. Validity as in the tuner runs.
- Prediction: about 9,550 J and 52-54 J/correct, p95 about 5.7 s, quality passes; the length check (floor 250.1 tokens) can go either way, 1 to 3 of 3 pass.
- Rule: AWQ counts as a passing setting only if all three pass. No B or C runs are interleaved, so a comparison with them is across series and indicative only.
- README correction: the December AWQ run missed the length floor by 0.13 tokens, not 0.2.
- **Result: 3 of 3 valid and 3 of 3 PASS, so AWQ at 650 MHz counts as a passing setting.** `AWQ-650-20261227-131404-9a2ccd` 9,612 J, `-131723-` 9,633 J, `-132039-` 9,510 J; 181 correct each; mean 9,585 J, 52.96 J/correct (41.3% below stock), p50 3.33 s, p95 5.69 s. Length 250.66, 250.50, 250.44 tokens against the floor of 250.10: a pass each time, always by less than 0.6 tokens.
- Across series, same clock, indicative only: J/correct is 6.7% below B (56.74) and 3.2% below C (54.69) of `results/c_repeats_floorfix.jsonl`. **Energy per output token is not lower:** 0.1913 J against 0.1900 for B and 0.1854 for C. The lower energy goes with answers that are 7.3% shorter than B's.
- Consequence: B is not the best existing setting on J/correct. The kernel result (C against B at identical settings) is unaffected. Not tested: AWQ with our head, AWQ at other clocks, AWQ on held-out questions.
