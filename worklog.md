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
- 2026-12-10 — Saved the previously delivered baseline review and subsequent research assessment in BASELINE_REVIEW.md, including literature/company evidence and next steps. This was documentation only: no new tests, GPU measurements, source changes, or freeze. Baseline values cited remain from results/baseline.jsonl and results/baseline_r1.5.jsonl.
- 2026-12-10 — Reviewed Raj's capstone feedback and checked the cited paper, official vLLM release pages, installed package metadata, and existing attention implementation. Mentor requests kernel contribution as the primary outcome; this conflicts with plan.md's kernel-as-stretch ordering. Recommended separating settings savings from incremental kernel savings and profiling the active backend before choosing a kernel. No GPU measurement, dependency change, judge edit, or plan change performed.
- 2026-12-10 — Incorporated Raj's feedback and Codex's BASELINE_REVIEW.md (no GPU run, judge not frozen).
  **Changed:**
  - Re-scoped plan.md/AGENTS.md: the Triton kernel is central (Phase 5); results reported as two numbers (settings saving, then kernel saving); demo 28 Dec, final 31 Dec.
  - Pinned vLLM 0.35.0 (tag v0.35.0 = 4cc0dd4cb95e, wheel sha256 c1d27131…).
  - workload.json makes 1.5 req/s primary and 3 req/s secondary; run.py/sweep.py read it and refuse a trace/baseline mismatch.
  - judge ENERGY_TOL 0.02 → 1e-4 (accounting tolerance), and J/correct now ranks on the judge's own integral.
  - phase0_probe now measures energy and tokens over the same interval.
  - baseline_report.md reworded per review (§10 maps each comment).
  **Predicted (estimate from Qwen3-4B config, not measured):** a bf16 decode step reads ~8.0 GB of weights vs ~0.2–0.5 GB of KV, so KV is ~3% of bytes at 1.5 req/s. An FP8-KV attention kernel is therefore capped at ~1.5%; the weight path is the likelier kernel target. To be checked by profiling.
  **Measured (CPU only):** pytest 134 passed, 1 skipped. Re-judged in memory with the new tolerance: all 6 baselines pass; all 6 busy-only claims fail energy_scope only. Baseline means unchanged: 90.213 (baseline_r1.5) / 47.111 (baseline) J/correct.
  **Next:** user sign-off on 1.5 req/s primary → Step 3 cheat runs → freeze with `--baseline results/baseline_r1.5.jsonl`.
- 2026-12-10 — Added the mentor-driven kernel-first scope and research strategy to BASELINE_REVIEW.md, superseding its earlier settings-first sequencing. Documented the profiling proposal, incremental-kernel comparison, falsifiable hypotheses, ablations, and held-out evaluation. Documentation only; no new measurements or changes to source, judge, or experimental inputs.
- 2026-12-10 — Merged Codex's kernel-first addendum (BASELINE_REVIEW.md) into plan.md and AGENTS.md. Docs only: no GPU run, no source or judge change.
  - The headline is now an A/B/C ablation: kernel saving 1−E_C/E_B, with C keeping B's settings unchanged.
  - Kernel profiling starts right after the freeze; the settings search is bounded.
  - New proposal milestone (6a), and held-out sets declared before any kernel result (6b).
  - Worklog entries now have five parts: hypothesis, change, predicted, measured, interpretation.
