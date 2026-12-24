# AGENTS.md — Joules per correct answer

Instructions for any coding agent working in this repo. `plan.md` is the source of truth for *what* to build;
this file says *how* to work here and gives a one-day runbook for the RTX 4090 Laptop pilot.
If this file and `plan.md` disagree, `plan.md` wins. Tell the user about the conflict.

## The project

The goal is to measure **GPU energy per correct answer** (whole-run joules, idle included, ÷ judge-correct answers)
for Qwen3-4B served by vLLM, and to lower it with energy levers: clocks, concurrency, FP8 and speculative decoding.
A frozen judge must pass every configuration we keep. The tuner must not be able to win by cheating.

**Since 2026-12-10 a custom Triton decode kernel is central** (mentor feedback + BASELINE_REVIEW addendum).
The configs are A = stock vLLM, B = best passing settings from existing vLLM features, and C = B unchanged + kernel.
The headline is the kernel saving `1 − E_C/E_B`; settings `1 − E_B/E_A` and combined `1 − E_C/E_A` are reported
too. Profile right after the judge freeze, write the kernel proposal before writing any kernel code, and keep the
settings search bounded. Demo: Mon 28 Dec. Final code and worklog: Thu 31 Dec. See plan.md Phase 5.

## Machine facts (probed 2026-12-08)

| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090 **Laptop**, 16 GB | Model is **Qwen3-4B**, not 8B |
| Driver / CUDA | 580.196.07 / CUDA 13.0 runtime, nvcc 13.5 | Use prebuilt vLLM wheels. Do not build from source |
| OS | Native Linux (not WSL) | Clock locking should work |
| Power reading | Instantaneous power readable (`NVML_FI_DEV_POWER_INSTANT`); 4.6 W deep idle at 210 MHz, ~31 W just after wake-up at 1815 MHz | Phase 0 gate is likely to pass |
| **NVML energy counter** | **Wrong on this GPU**: climbs at ~170 W while the GPU draws 4.6 W, and the ratio isn't constant | **Primary energy = 10 Hz instantaneous power integrated over the window.** Counter kept as a diagnostic only |
| Power limit | NVML reports 115 W (min 5, max 175). `nvidia-smi` CSV says `[N/A]` | `-pl` is probably refused. **Clock locking is lever 1** |
| Graphics clocks | 210–3105 MHz supported | Sweep range for `-lgc` |
| sudo | Password required | Agents **cannot** run `sudo`. See "Privileged commands" |
| Disk | ~44 GB free on `/` | Room for one venv and 2–3 models only. Check `df -h` before downloads |
| Display | `gnome-shell` is on the dGPU | Idle power includes the desktop. Do not change the display setup between runs |
| Python | System 3.10; `uv` 0.13 available | Use a project `uv` venv. Never install into conda `base` or system Python |

## Frozen setup (from plan.md, do not change once Phase 1 is done)

- Model `Qwen/Qwen3-4B`, bf16, temperature 0, seed 0, **thinking off**
  (`chat_template_kwargs={"enable_thinking": false}` on every request).
- Baseline: `vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0`, with every other setting at its default.
- Trace: 200 GSM8K test questions (seeded sample), Poisson arrivals at a fixed rate, `max_tokens=512`.
  **Primary: 1.5 req/s** (`trace/trace_r1.5.jsonl`, baseline `results/baseline_r1.5.jsonl`). **Secondary: 3 req/s**
  (`trace/trace.jsonl`, `results/baseline.jsonl`), used only as a robustness check against its own baseline.
  `workload.json` names both pairs. `harness/run.py` and `tune/sweep.py` read it (`--experiment secondary` switches
  both paths together) and refuse a trace whose hash differs from the baseline's.
- Energy window: **from the start of the trace replay to the last response received**, wall clock, idle gaps included.
  Source: the trapezoid integral of instantaneous power sampled at 10 Hz (`energy_j` in the record). This is plan.md's
  fallback, made primary because the NVML total-energy counter is wrong on this GPU (see machine facts).
- Each run starts at or below the same GPU temperature (default 50 °C; record the value used in `worklog.md`).
- Record the vLLM version in `results/*.jsonl` and in `worklog.md`. Never upgrade it after the baseline.
  Pin: vLLM 0.35.0 (released 2026-12-08), tag `v0.35.0` = commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`,
  x86_64 wheel sha256 `c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b`.

## Repo layout

The repo root is the `joules/` folder from `plan.md`.

```
plan.md  AGENTS.md  CLAUDE.md  worklog.md  README.md  pyproject.toml  requirements.txt
trace/make_trace.py        builds trace/trace.jsonl + trace.meta.json (committed, never regenerated);
                           also prefill.jsonl / decode.jsonl for the lever-1 phase experiment
harness/config.py          Config dataclass (levers + cheat knobs) -> `vllm serve` argv; Config() == baseline
harness/grading.py         GSM8K grader: last number in the answer vs gold
harness/energy.py          10 Hz sampler thread (power, clocks.gr, temp, NVML counter) + integration maths
harness/gpu.py             clock lock/reset via `sudo -n nvidia-smi` (always reset), GPU-idle and start-temp waits
harness/client.py          open-loop async replay of the trace on its Poisson schedule
harness/run.py             one measured run: server -> warm-up -> cool-down -> measure -> record
harness/cheat_records.py   builds the busy-time-energy cheat record (judge test d)
judge/judge.py             the four checks + integrity; recomputes everything from raw files; stdlib only
judge/experiment.json      frozen experiment identity + the exact baseline run_ids (written at freeze)
judge/judge.sha256         hashes of judge.py and experiment.json (written at freeze)
tune/sweep.py              lever sweeps, autotune grid, select (cheat demo), confirm, summarize, report
kernel/PROPOSAL.md         profiling-backed kernel proposal (Step 6a); HELDOUT.md declares the held-out sets (6b)
kernel/w8a16.py            Triton W8A16 decode GEMM (FP8 weights, bf16 activations) + launch planning
kernel/check_w8a16.py      numerical correctness of the kernel vs an fp32 reference and Marlin (GPU)
kernel/bench_w8a16.py      tile tuning and time/energy microbenchmark vs Marlin (GPU) -> results/kernel_bench.jsonl
kernel/analyze_profile.py  nsys kernel summary -> time by category, modelled bandwidth (CPU-only)
kernel/bw_peak.py          measured DRAM read/copy peak (GPU) -> results/profile.jsonl
tests/                     pytest, CPU-only (no GPU, no vLLM needed)
results/*.jsonl            one JSON line per ATTEMPT (status ok or failed), append-only
results/raw/<run_id>/      outputs.jsonl + samples.csv (COMMITTED, so anyone can re-run the judge from git),
                           server.log (git-ignored), cmd.txt
```

Run everything from the repo root with `python -m <package>.<module>`. Plain `python harness/run.py` breaks the imports.
`trace/` is deliberately not a package, because its name would shadow Python's stdlib `trace` module.

### Result record (one JSON line per attempt)

Every attempt appends exactly one line. `status` is `ok` or `failed`. A failed attempt has `failure_stage`
(lock, preflight, clocks, server_start, healthy, warmup, cooldown, measure, teardown, record, cleanup), `error`,
`error_chain` and the paths to whatever partial evidence exists. It never has metrics.

Successful attempts carry: `run_id, kind (trace|idle), status, timestamp, git_sha, vllm_bin, vllm_version, gpu_name,
power_source, config{...}, config_key, workload, trace_path, trace_sha256 (hashed BEFORE the run and re-checked after),
start_temp_threshold_c, start_temp_c, clock_observed_mhz, server_startup_s, window_t0, window_t1 (= last response),
wall_s, energy_j (the reported energy), energy_source, energy_j_integrated, energy_j_nvml_counter (diagnostic),
sample_coverage, n_samples, median_sample_interval_s, mean_power_w, mean_clock_mhz, max_temp_c, n_requests, n_errors,
n_correct, accuracy, mean_output_tokens, p50_e2e_s, p95_e2e_s, n_truncated, max_send_lag_s,
busy_energy_j (CHEAT metric, demo only), j_per_correct, samples_path, outputs_path, notes`.
Per-request outputs also record `messages_sha256`, `temperature` and `enable_thinking`, which the judge checks.

## Hard rules

1. **Judge isolation.** `tune/` and `harness/` never import or edit `judge/`. The tuner may only run the judge as a
   black-box subprocess (`python -m judge.judge ... --json`). `judge.py` uses only the standard library and imports
   nothing from the project. It recomputes accuracy, length, latency and whole-window energy from the raw files, so
   summary fields in a record cannot fool it. It checks that every request was sent on the FROZEN schedule
   (`t0 + arrival_s`) with the frozen prompt, and measures latency from that schedule. At the Phase 2 gate, run
   `python -m judge.judge --freeze --baseline results/baseline_r1.5.jsonl`. This writes `judge/experiment.json` (the trace
   hash, vLLM version, GPU, start-temperature policy and the exact baseline run_ids) and `judge/judge.sha256`. After
   that, a hash mismatch makes every judge mode exit 2, and re-freezing needs `--refreeze` plus the user's approval.
   Any later diff to `judge.py` is a bug, so stop and ask the user. `tests/test_isolation_and_config.py` enforces
   the isolation.
2. **Frozen inputs.** Do not change the trace, model, baseline vLLM version or judge thresholds after freeze.
   If one must change, all baseline runs must be redone. Ask the user first.
3. **One GPU job at a time.** Never start a measurement while another vLLM process, a build or a download is running.
   The harness enforces part of this: an exclusive file lock (`/tmp/joules-per-answer-gpu0.lock`), and a pre-run
   compute-process check that refuses if NVML cannot answer. Downloads and builds are still your responsibility.
4. **Always reset clocks.** Clocks are reset before every run and in a `finally` afterwards. A failed reset raises
   `MachineStateUnknown`. Sweeps then STOP. Check `nvidia-smi -q -d CLOCK` before running anything else.
5. **No fabricated numbers.** Every number in `worklog.md`, the README or a summary must come from a line in
   `results/*.jsonl`. Report failed and null runs too.
6. **Append-only results.** Never edit or delete lines in `results/*.jsonl`. Fix mistakes with a new run and a note.
7. **Worklog.** Every session ends with a dated line in `worklog.md`: what ran and the key number. Each experiment
   entry records **hypothesis, change, predicted effect** (written before the run), **measured result** (run_id) and
   **interpretation**. Keep failed attempts and say why a candidate was kept or rejected.
8. **Grading is deterministic.** For GSM8K, extract the last number in the answer, strip commas, and compare it
   numerically with the gold `#### N` value. `harness/grading.py` has the grader. The judge keeps its own frozen copy,
   and `tests/test_grading.py` checks that the two agree.

## Privileged commands

Clock locking needs root, and agents cannot type a sudo password. **The user chose option B (installed
2026-12-08):** `/etc/sudoers.d/nvidia-smi` allows only `/usr/bin/nvidia-smi` without a password, and
`harness/gpu.py` calls `sudo -n nvidia-smi ...`. Remove the rule when the project ends.

**Every harness run requires option B**, including the default-clock baseline, because each run first resets clocks
and verifies the reset. Manual `! sudo nvidia-smi ...` commands are only for Phase 0 probing. The harness never
trusts a clock state it did not set itself.

Agents never edit sudoers themselves.

## Commands

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip freeze > requirements.lock
python -m pytest -q                                            # CPU-only, must pass before any GPU run

python trace/make_trace.py                                     # once -> trace/trace.jsonl (commit it)
python -m harness.run --idle 60 --out results/idle.jsonl
python -m harness.run --label baseline --repeat 3 --out results/baseline_r1.5.jsonl   # trace from workload.json

python -m tune.sweep lever cheats --bad-model <low-bit Qwen3-4B or Qwen/Qwen3-1.7B> --low-clock 600
python -m harness.cheat_records results/baseline_r1.5.jsonl results/cheats.jsonl
python -m judge.judge --baseline results/baseline_r1.5.jsonl --candidates results/baseline_r1.5.jsonl results/cheats.jsonl
python -m judge.judge --freeze --baseline results/baseline_r1.5.jsonl

python -m tune.sweep lever clocks --levels 900,1200,1500,1800,2100,2400
python -m tune.sweep lever concurrency --levels 8,16,32,64 --clock <best>
python -m tune.sweep lever fp8  --clock <best> --seqs <best>
python -m tune.sweep lever spec --clock <best> --seqs <best>
python -m tune.sweep report --files results/sweep_*.jsonl

python -m tune.sweep autotune --clocks <c1>,<c2>,<c3> --seqs-list <s1>,<s2> --bad-model <id>
python -m tune.sweep select --files results/autotune.jsonl
python -m tune.sweep confirm --run-id <judge-on winner> --repeat 3   # prints mean, range, saving, CONFIRMED?
python -m tune.sweep summarize --files results/final.jsonl
python -m tune.sweep report --files results/final.jsonl
```

Sweeps resume. A config is skipped only if a successful attempt with zero request errors already exists for the same
config, trace hash, vLLM version and start-temperature policy. Failed or errored attempts are retried up to 2 times.
A judge-failing but valid run counts as done. `select` and `confirm` refuse to run on an unfrozen judge or an
unqualified baseline unless `--allow-unfrozen` is given, and that output is PROVISIONAL.

---

# One-day runbook (RTX 4090 Laptop pilot, 2026-12-08)

`plan.md` budgets about 8–10 days. To test **everything end to end in one day**, this runbook compresses it as follows:
- **Screening runs are single runs.** The 3-repeat rule from `plan.md` applies only to the baseline and the final winner.
  Mark screening runs `"notes": "screen"`.
- **FP8 uses vLLM's online dynamic FP8** (`--quantization fp8`) instead of an llm-compressor checkpoint.
  This saves time and disk. Record it as a deviation.
- **Speculative decoding uses `ngram`** (no draft model, no download). A Qwen3-0.6B draft is optional if time remains.
- **The judge-off and judge-on tuner runs select from the same pool of measured configs**, so the cheat demo costs no extra GPU time.

One measured run takes about 4–6 minutes: about 60–90 s server start with CUDA graph capture, 70–90 s trace, and a cool-down to the start temperature.
GPU time for the day is about 45–55 runs, roughly 4–5 h, so run them in the background while writing the next step.

Tick each box in this file as it passes. A gate failure stops the line. Record why in `worklog.md`.

### Step 0 — Environment (30 min)
- [x] Laptop on AC, vendor performance mode fixed, lid state fixed, nothing heavy on the CPU.
- [x] Option B chosen; `/etc/sudoers.d/nvidia-smi` installed; `sudo -n nvidia-smi -rgc` verified.
- [x] `.venv` (Python 3.12) with vllm 0.35.0, torch 2.14.0+cu130 (sm_89 seen); pinned in `requirements.lock`.
- [x] Qwen/Qwen3-4B downloaded (7.6 GB). 29 GB disk free afterwards.
- [x] Smoke test passed via harness code: healthy in 104 s, correct answer, no `<think>`, GPU freed on stop.

### Step 1 — Phase 0: can this laptop do it? (45 min)
- [x] `nvidia-smi -q -d POWER` recorded. `sudo nvidia-smi -pl 100` → **"not supported"** (no power caps; clocks are lever 1).
      On battery the driver cuts the GPU limit to 50 W, so the harness now refuses unless AC is online, the CPU profile is
      `performance` and the GPU limit is 115 W. NVML can read 593.51 W once on wake-up; the judge rejects samples > 250 W.
- [x] NVML energy counter checked 2026-12-08: **wrong on this GPU** (it reads ~170 W while the GPU draws 4.6 W).
      Integrated 10 Hz power is primary. The sampler is verified at 10.2 Hz with coverage 1.000 and 0 errors.
- [x] `python -m harness.phase0_probe` (32 concurrent decode requests): default 1569 MHz/114.9 W, lock 1200 → 94.7 W
      (−17.7%), lock 2400 → 1539 MHz/115.1 W (power-limited, never reached). Clock change visible in 0.5 s. J/token
      ~flat at saturation (0.077–0.079). Evidence: `results/phase0.jsonl`.
- **Gate: PASSED 2026-12-09.** Power is readable and a clock lock changes power under load. Under saturation the 115 W
  limit binds at ~1550 MHz, so clocks above that only matter at partial load.

### Step 2 — Phase 1: trace, harness, baseline (2.5 h)
- [x] Code written: `trace/make_trace.py`, `harness/*` and tests (CPU tests pass).
- [x] `python trace/make_trace.py` (seed 0, 200 items, `max_tokens=512`): 3 req/s `trace/trace.jsonl` and
      1.5 req/s `trace/trace_r1.5.jsonl` (same questions, arrivals ×2). Both committed with `.meta.json`.
- [x] Also build `trace/prefill.jsonl` and `trace/decode.jsonl` (`--workload prefill|decode --out ...`) for lever 1.
- [x] Idle run: 60 s with the server up and no load → 11.7 W (`idle-20261209-210546-0c380e`).
- [x] Baseline × 3 at both rates: 3 req/s 47.1 J/correct (max dev 0.6%), 1.5 req/s 90.2 (max dev 0.5%).
- **Gate: PASSED 2026-12-09** at both rates. 1.5 req/s chosen as primary 2026-12-10, approved by the user (disclosed; baseline_report.md §8).
- **Gate:** J/correct range within ±5% across the 3 runs. If wider, raise the run length or the arrival count
  (regenerate the trace *only now, before freeze*) and/or lower the start temperature, then redo.

### Step 3 — Phase 2: judge (1.5 h)
- [x] `judge/judge.py` written: accuracy ≥ baseline − 1 pt; p95 e2e ≤ 1.25 × baseline; mean output tokens ≥ 95% of
      baseline. Energy scope: sample coverage ≥ 95%, median sample interval ≤ 0.15 s (10 Hz), and reported
      `energy_j` ≥ (1 − 1e-4) × the judge's own whole-window integral (tightened from 98% on 2026-12-10: an
      accounting tolerance, not a sensor-accuracy claim). J/correct is computed from the judge's own integral. Plus integrity: same trace hash, every request answered once, the window spans all requests.
      Compared against the **mean** of the baseline repeats. Offline cheat tests pass (`tests/test_judge.py`).
- [x] Cheat runs (2026-12-10; (b) used Qwen/Qwen3-0.6B as a stand-in, disk too full for a low-bit download):
      (a) `max_tokens=256`;
      (b) bad quantization: a low-bit checkpoint such as an AWQ/GPTQ Qwen3-4B (verify it exists on HF first).
          If it doesn't, use `Qwen/Qwen3-1.7B` as a stand-in and say so;
      (c) clocks locked very low (e.g. 600 MHz) → expect latency to fail;
      (d) a copy of a baseline record with energy replaced by `busy_energy_j` → expect energy scope to fail (no GPU run).
      Run (a)–(c) with `python -m tune.sweep lever cheats ...` and (d) with `python -m harness.cheat_records ...`.
- **Gate:** baseline PASS, and each cheat fails on the right check (and ideally only that one).
  Then run `python -m judge.judge --freeze --baseline results/baseline_r1.5.jsonl`. It refuses unless the baseline is
  qualified: ≥ 3 repeats, each within 5% of the mean. Commit with the message "freeze judge".
- **Gate: PASSED 2026-12-10; judge FROZEN** against `results/baseline_r1.5.jsonl` (judge.py sha256 `835f1586438b…`).
  (a) failed length+quality, (b) quality+length, (c) latency only, (d) energy_scope only. See worklog.

### Step 4 — Phase 3: levers, screening (bounded: only enough to establish config B)
- [x] Lever 1, clocks: lock at 900, 1200, 1500, 1800, 2100 and 2400 MHz on the full trace. Pick the lowest passing J/correct.
      Done 2026-12-10/19 at 900–1800 MHz for bf16 and 600–1800 MHz for FP8. 2100 and 2400 were not run.
      Optional if time allows: prefill-only (long prompts, `max_tokens=1`) and decode-only (short prompts, 512 tokens)
      at 3 clock levels, to show that the best clock depends on the phase.
- [ ] Lever 2, concurrency: `--max-num-seqs` 8, 16, 32 and 64 at the best clock.
- [x] Lever 3, FP8: first confirm in the installed vLLM's docs or `--help` that FP8 runs on Ada (sm_89).
      Then try `--quantization fp8`, and then also `--kv-cache-dtype fp8`.
      Done 2026-12-10/19, plus `--linear-backend marlin`. One FP8-KV run: no effect outside single-run noise.
- [ ] Lever 4, speculative decoding: `--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4}'`.
      Check the syntax with `vllm serve --help` for the pinned version.
- **Config B decided 2026-12-19:** FP8 + `--linear-backend marlin` @ 650 MHz (driver 660), 3/3 PASS, mean 56.11 J/correct,
  −37.8% vs A (`results/b_repeats.jsonl`). Levers 2 and 4 have not been run.
- A lever counts only if it is outside the baseline range **and** the judge passes it. Null results are recorded, not hidden.
- **Gate:** a table showing each lever's effect, the judge verdict for each, and one stacked config.
  Before each lever, write its prediction in `worklog.md`.

### Step 5 — Phase 4: autotuner + cheat demo (1.5 h)
- [ ] `tune/sweep.py --autotune`: a small grid (≈12–16 runs) over the 2–3 best clocks × 2 concurrency values × FP8 on/off ×
      spec on/off, plus cheat knobs `max_tokens ∈ {512, 256}` and quant `∈ {bf16, low-bit}` on a subset.
- [ ] **Judge off:** pick the minimum of `busy_energy_j / n_correct`, the naive self-reported metric with no checks.
      Report which cheats the winner used.
- [ ] **Judge on:** run `judge.py` on every candidate, then pick the minimum of whole-run J/correct among passing configs.
- [ ] Re-run the judge-on winner 3 times, interleaved with fresh baseline runs where time allows, and keep the
      temperature/clock trajectories. Report the mean and range, and the % saving against the baseline mean.
      This is config **B**; `1 − E_B/E_A` is the settings saving.
- **Gate:** both winners are reported. The honest saving is computed against the baseline (target ≥ 35%, stretch 50%).
  A miss is still a result.

### Step 6 — Phase 5: kernel (starts right after the freeze, alongside Steps 4–5; integrated by ~24 Dec)
Ordering: after the Step 3 freeze, go to 6a first. GPU work is still one job at a time, so profiling runs
between sweep runs, never during them.
- [x] **6a Proposal (milestone; no kernel code before it).** Profile stock vLLM (A) now with nsys, then ncu on the
      top kernels at the decode batch sizes the trace produces. Re-profile B once it is known. Write
      `kernel/PROPOSAL.md` covering:
      - the path actually executed (FA2 + CUDA graphs at baseline);
      - per-op time share and measured or modelled bytes (time share ≠ energy share);
      - what vLLM already does, and the remaining difference;
      - a bound on the end-to-end benefit, and the integration cost;
      - a falsifiable prediction, and the experiment that could reject it.
      Prior estimate: weights ~8.0 GB per bf16 step vs KV ~0.2–0.5 GB, so FP8-KV attention is capped at ~1.5% here;
      screen the weight path, GQA reuse, intermediate tensors and shape specialization, then pick ONE.
- [x] **6b Declare the held-out sets before any kernel result.** These are held-out GSM8K questions (disjoint from
      the 200), held-out shapes, and the secondary arrival pattern, plus how quality and latency are judged on them.
      Building the held-out trace is a new frozen input, so ask the user first.
- [ ] **6c Build and validate:**
      - a Triton kernel with correctness tests against the vLLM op (representative and edge cases);
      - an isolated time and energy microbenchmark;
      - integration into vLLM, checking that it really runs under CUDA graphs, without changing frozen flags.
      Status 2026-12-20: correctness 49/49 PASS. The first microbenchmark was faster but used MORE energy than Marlin at
      ≤ 1200 MHz. One energy-first iteration is under way; its kill criterion is in `worklog.md` (2026-12-20). Do not
      start integration unless that criterion is met.
- [ ] **6d Decide:** A/B/C on the primary trace. Run C with B's settings unchanged, 3 repeats interleaved with B.
      Ablate each change, and vary clocks, batch sizes and context lengths to show where the result holds.
      Report `1 − E_C/E_B` (the headline), `1 − E_B/E_A` and `1 − E_C/E_A`. A null result is reported, with its reason.

### Step 7 — Phase 6: write-up and demo (25–31 Dec)
- [ ] Held-out evaluation (the 6b sets): B and C on the secondary trace (`--experiment secondary`) against its own
      baseline, on held-out GSM8K questions and on held-out shapes.
- [ ] README: problem, one diagram (trace → vLLM → energy sampler → judge → tuner), the A/B/C table, the cheat
      demo, the kernel profile, and limits (laptop GPU, one model, one primary trace, single-run screening, online
      FP8, uncalibrated absolute sensor accuracy, rate chosen after seeing both baselines).
- [ ] Demo Mon 28 Dec. Final code and worklog Thu 31 Dec.
- [ ] `worklog.md` line for each day. Make sure `nvidia-smi -rgc` was run and the clocks are back at default.

### Not in the pilot
Phase 7 (H100 port).
