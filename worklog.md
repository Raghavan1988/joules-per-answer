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
- Wrote `AGENTS.md` (rules + one-day runbook) and `CLAUDE.md` (imports AGENTS.md).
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

**External review (Codex)**
- Codex completed a repository review and a second pass and wrote `CODEX_REVIEW.md` (findings R01–R14 with source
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

**Codex review R01–R14: ADDRESSED**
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

- 2026-12-09 — Codex reviewed baseline_report.md against committed results, raw outputs/samples, and current harness/judge/tuner code. CPU tests and both baseline self-judgments passed. Recomputed baseline means: 47.111 J/correct for results/baseline.jsonl and 90.213 J/correct for results/baseline_r1.5.jsonl (the three run_ids in each file). Comments delivered in chat: distinguish power limiting from throughput saturation, qualify Phase 0 J/token due to mismatched windows, separate accounting tolerance from sensor accuracy, and route the selected trace/baseline consistently before freeze. No GPU run, source change, report edit, or freeze performed.

---

## 2026-12-10 (Wednesday) — mentor feedback, review round 2, re-scope, Step 3 started

**Inputs received**
- Mentor feedback from Raj:
  - Make the Triton kernel the central deliverable ("the second number is the first").
  - Pin the vLLM version.
  - Keep the judge out of the agent's reach.
  - Keep a predicted/changed/measured worklog.
  - Demo Mon 28 Dec; final code and worklog Thu 31 Dec.
- Codex saved its baseline review as `BASELINE_REVIEW.md` (10 comments plus a research assessment). Later it added
  a kernel-first addendum: A/B/C ablation, profiling-backed proposal, discovery vs held-out evaluation.
  Docs only on Codex's side; no measurement.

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
