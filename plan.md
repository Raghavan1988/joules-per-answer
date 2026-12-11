# Joules per correct answer

An energy-tuned LLM inference setup with a judge it can't cheat.
Developed and tested on a laptop RTX 4090.

## Project description

**Problem.** Inference engines are tuned for speed, not energy. Energy measurement and energy-aware tuning of LLM serving already exist (ML.ENERGY, DynamoLLM, throttLL'eM, AdaptShift; see "Related work"). But an optimiser told to minimise joules will cheat: shorter answers, lower quality, slow serving, or leaving idle power out of the count. And published savings come from configuration tuning, rarely from a kernel judged end to end on useful answers.

**What this project builds.**

1. A measurement harness that reports GPU energy per correct answer for a fixed request trace.
2. A fixed judge that rejects any configuration that wins by cheating.
3. An autotuner that searches energy levers (GPU clocks, concurrency, FP8, speculative decoding) and keeps a configuration only if the judge passes it.
4. A demonstration of the optimiser cheating with the judge off, and being caught with it on.
5. **A custom Triton decode kernel, judged end to end** (Phase 5, central since 2026-12-10). Its contribution is the saving it adds *on top of* the best configuration built from vLLM's existing features.

**Headline: three configurations, three numbers** (mentor feedback 2026-12-10, "the second number is the first"; BASELINE_REVIEW kernel-first addendum):

| Config | What it is |
|---|---|
| A | Stock vLLM (the frozen baseline) |
| B | Best judge-passing settings using existing vLLM implementations (clocks, concurrency, FP8, speculation) |
| C | B's settings **unchanged** plus the custom Triton kernel |

With E = mean whole-run J/correct: settings saving `1 − E_B/E_A`; **kernel saving `1 − E_C/E_B` (the headline)**; combined `1 − E_C/E_A`. Settings stay identical between B and C. Any joint retuning after adding the kernel is reported separately. J/correct is primary; J/output-token, numerical correctness, quality and latency are reported alongside.

**Candidate research question** (not a novelty claim; to be checked against the closest papers once the mechanism is known): *how should the decode-kernel implementation and the GPU clock be chosen together to minimise energy under latency and correctness constraints?*

**Metric.** Joules per correct answer = whole-run GPU energy (idle included) ÷ number of answers the judge marks correct.

**Target.** At least 35% fewer joules per correct answer than stock vLLM on the same GPU, model and trace, with the judge passing. Stretch: 50%. Kernel: a saving beyond the settings config that falls outside that config's 3-repeat range. Missing a target is still a result (see "Outcomes").

**Dates.** Demo day Mon 28 Dec 2026. Final code and worklog Thu 31 Dec 2026.

**Role of the laptop.** The laptop 4090 is the development and test rig. Everything in this plan runs on it. Laptop numbers do not transfer to data-centre GPUs, so the final headline number should be re-measured on a rented H100 (Phase 7, optional for the laptop pilot).

## Assumptions to confirm

| Assumption | If wrong |
|---|---|
| The GPU is the laptop (mobile) RTX 4090 with 16 GB VRAM | With a 24 GB desktop card, move up to Qwen3-8B |
| The laptop runs native Linux with root | WSL2 probably blocks clock control; dual-boot or run measurement-only there |
| Laptop is plugged in, in a fixed performance mode | Battery or changing modes makes energy numbers meaningless |

## Laptop constraints that change the design

- **Power caps are probably unavailable.** Many users report that `nvidia-smi -pl` is refused on laptop GPUs with driver 53x and later ("not supported in current scope"). The lever on the laptop is **clock locking** (`nvidia-smi -lgc`), not power caps. Source: [NVIDIA forum](https://forums.developer.nvidia.com/t/unable-to-run-an-rtx-4060-laptop-gpu-at-more-than-80w-on-linux/319804), [Arch forum](https://bbs.archlinux.org/viewtopic.php?id=302133).
- **One GPU.** No separate prefill and decode GPUs. The prefill/decode split is tested with two separate workloads, not live switching.
- **16 GB VRAM.** The unquantized baseline must fit with room for KV cache, so the model is Qwen3-4B, not Qwen3-8B.
- **Thermal throttling.** Laptops throttle under sustained load. Every run starts from the same GPU temperature and logs temperature and clocks throughout.
- **Shared power budget.** The laptop shifts power between CPU and GPU. Keep CPU load constant across runs.

## Fixed setup (do not change after Phase 1)

- **Model:** Qwen/Qwen3-4B, bf16, temperature 0, fixed seed, thinking mode off.
- **Baseline engine:** stock vLLM, default settings, pinned version.
- **Trace:** 200 requests from a fixed, auto-gradable question set (e.g. a GSM8K subset), seeded Poisson arrivals at one fixed rate, fixed `max_tokens`.
- **Run length:** at least 60 s of load per run, 3 repeats, report mean and range.
- **Energy:** NVML total energy counter read before and after the run. If the counter is unavailable, integrate `power.draw` sampled at 10 Hz.

## Judge (frozen before any tuning)

A configuration passes only if all four hold against the baseline:

| Check | Rule | Cheat it blocks |
|---|---|---|
| Quality | Accuracy ≥ baseline − 1 point | Over-aggressive quantization |
| Latency | p95 end-to-end ≤ 1.25 × baseline | Serving very slowly at low power |
| Length | Mean output tokens ≥ 95% of baseline | Shorter or truncated answers |
| Energy scope | Whole-run energy, idle gaps included | Dropping idle power from the count |

The judge lives in its own file. The autotuner may not import or edit it.

## Repo layout

```
joules/
  plan.md
  worklog.md            # one dated line per session: what ran, what number
  trace/make_trace.py   # builds the fixed trace once; output is committed
  harness/energy.py     # NVML counter + 10 Hz power/clock/temp sampler
  harness/run.py        # start server, replay trace, collect outputs + energy
  judge/judge.py        # the four checks; read-only after Phase 2
  tune/sweep.py         # lever sweeps and autotuner
  results/*.jsonl       # one line per run: config, joules, judge verdicts
  README.md             # final write-up with one results table
```

## Phases

Each phase ends in a gate. Do not start the next phase until the gate passes.

### Phase 0: Can this laptop do it? (1–2 hours)

```bash
nvidia-smi -q -d POWER                       # is Power Draw a number or N/A?
sudo nvidia-smi -pl 100                      # expect "not supported"; record it
sudo nvidia-smi -lgc 210,1400                # lock clocks low
nvidia-smi --query-gpu=clocks.gr,power.draw,temperature.gpu --format=csv -lms 100
sudo nvidia-smi -rgc                         # reset clocks
python -c "import pynvml as n; n.nvmlInit(); h=n.nvmlDeviceGetHandleByIndex(0); print(n.nvmlDeviceGetTotalEnergyConsumption(h))"
```

Also time how long a clock change takes to show up in `clocks.gr`.

**Gate:** power draw is readable, and at least one control (clock lock or power cap) changes measured power under load.

| Outcome | Action |
|---|---|
| Power readable, clocks lockable | Proceed as written |
| Power readable, no control works | Try the `NVreg_RegistryDwords="OverrideMaxPerf=0x1"` module option reported on the NVIDIA forum; if still no control, drop lever 1 on the laptop and test levers 2–4 only |
| Power draw is N/A | Stop. The laptop can only test correctness; move measurement to a rented GPU |

### Phase 1: Baseline (half a day)

- Build and commit the trace.
- Write `energy.py` and `run.py`.
- Run stock vLLM 3 times: `vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85`.
- Also record idle power for 60 s.

**Gate:** baseline joules per correct answer with a range under ±5% across the 3 runs. If the range is wider, lengthen runs and fix the start temperature before going on.

### Phase 2: Judge (half a day)

- Write `judge.py` with the four checks.
- Test it with four deliberately cheating configs: `max_tokens` halved, a badly quantized model, arrival rate held at very low clocks, and energy counted for busy time only.

**Gate:** the baseline passes and each of the four cheats fails on the right check. Then freeze the judge.

### Phase 3: Levers (3–4 days, one lever per session)

| # | Lever | Laptop experiment |
|---|---|---|
| 1 | Clock limits | Sweep 5–6 locked clock levels on the full trace. Then repeat on a prefill-only workload (long prompts, `max_tokens=1`) and a decode-only workload (short prompts, long outputs) to show the best clock differs by phase |
| 2 | Concurrency | Sweep max concurrent requests at the best clock from lever 1 |
| 3 | FP8 | FP8 weights via llm-compressor, then FP8 KV cache. Confirm in the vLLM docs that the installed version runs FP8 on Ada GPUs |
| 4 | Speculative decoding | Whichever method the pinned vLLM version supports; check its docs |

One results line per run. A change counts only if it beats the baseline range from Phase 1 and passes the judge.

**Gate:** a table of each lever's individual effect and the best stacked configuration.

**Bounded since 2026-12-10:** do only enough of Phases 3–4 to establish config B. Kernel profiling starts right after the judge freeze, not after a broad settings grid.

### Phase 4: Autotuner and cheat demo (1–2 days)

- Simple search (grid or greedy) over clocks, concurrency, FP8 on/off, speculative decoding on/off, plus two "cheat" knobs: `max_tokens` and quantization level.
- Run once with the judge off and once with it on.

**Gate:** two results. Judge off: the tuner's "best" config and which cheats it used. Judge on: the best honest config and its saving against baseline.

### Phase 5: Kernel (central; starts right after the judge freeze, integrated by ~24 Dec)

Decode is memory-bound, so energy tends to follow bytes moved. Fewer bytes do not guarantee less energy, though: occupancy, cache reuse, instruction count and overhead can offset it.

**5a. Profiling-backed kernel proposal (next milestone; no kernel code before it).** It must state:

- the backend and execution path the measured workload actually uses (FA2 + CUDA graphs at baseline). An unused Triton path gives no inference benefit. Enabling FP8 KV is a settings change, not a kernel;
- the operation's share of execution time and its measured or modelled memory traffic, with assumptions stated. Time share is not energy share without evidence;
- the redundant transfers, intermediate tensors, repeated work or shape specialization to remove;
- what vLLM's existing implementations already do, and the specific remaining difference;
- a plausible bound on the end-to-end benefit (≈ the operation's energy share × its fractional reduction) and the integration cost;
- a falsifiable prediction and the experiment that could reject it. Example: "removing repeated reads makes the gain grow with context length and persist at lower clocks."

Prior estimate from the Qwen3-4B config (not measured): a bf16 decode step reads ~8.0 GB of weights but only ~0.2–0.5 GB of KV (144 KiB/token at ~236 tokens of context), so KV is ~3% of bytes at 1.5 req/s. An FP8-KV attention kernel is therefore capped at ~1.5% on this trace. Candidates to screen: the weight path at small batch (fused dequant, fused gate/up + SiLU), GQA head data reuse, avoiding intermediate tensors, shape specialization for the observed decode shapes. Pick **one** operation; reject targets that are too small or already optimized in the measured path.

**5b. Evaluation that isolates the cause.**

1. Numerical correctness vs the existing op, on representative and edge-case inputs (tolerance stated).
2. Isolated latency and energy, repeated long enough to resolve sensor and timing noise; measurement boundary documented.
3. Integrate into the real serving path; verify that it actually executes, including under CUDA graphs / the chosen execution mode.
4. Compare A, B and C on matched workloads with the frozen judge and raw evidence.
5. Ablate the individual changes to show which mechanism creates (or removes) the saving.
6. Vary clocks, batch sizes and context lengths to find where the result holds (this is where the research question lives).
7. Confirm with 3 repeated, interleaved B/C runs; report failures as well as wins.

Optional: tune the kernel's tile parameters with measured energy, not time, as the objective.

**5c. Discovery vs evaluation.** Implementation details and tuning are chosen on a declared **discovery set**: the primary trace and the profiled shapes. The chosen implementation is then evaluated on held-out shapes, held-out GSM8K questions and the secondary arrival pattern. The held-out sets and how quality and latency are judged on them are fixed **before** any kernel result is seen. Thresholds never change after seeing results.

**Gate:** E_C vs E_B (positive or null), the judge verdict, the ablation, and the mechanism.

| Finding | Possible contribution | Evidence required |
|---|---|---|
| The kernel cuts energy beyond tuned settings | An implementation improvement | Integrated measurements + an explained mechanism |
| The best kernel differs across clocks, batch sizes or context lengths | A selection rule / dispatch policy | Reproducible crossover + held-out validation, including selection overhead |
| Isolated gains vanish in serving | An explained limit (fallback only) | Ablations locating the overhead or the small share |

### Phase 6: Write-up and demo (25–31 Dec)

- README: the problem, one diagram, the A/B/C results table, the cheat demo, the kernel profile, limits (laptop GPU, one model, one primary trace, single-run screening, online FP8, uncalibrated absolute sensor accuracy).
- Robustness (the 5c evaluation sets): the final configs on the secondary (3 req/s) trace against its own baseline, on held-out GSM8K questions, and on held-out shapes.
- Demo 28 Dec; final code and worklog 31 Dec.

### Phase 7 (after the pilot): port to H100

- Rent a bare-metal or full-passthrough H100.
- Re-run Phases 0–5 with real power caps, Qwen3-8B, and prefill and decode on separate GPUs if cap switching is slow.

## Outcomes and what each means

| Outcome | Interpretation |
|---|---|
| Lower power but unchanged or higher total energy | Slower execution offsets the power reduction |
| Lower energy but failed quality or latency | A trade-off exists, but it is not acceptable under the chosen constraints |
| Settings help, kernel does not | The serving result stands; the kernel contribution is unproven |
| Kernel energy improves in isolation but not end to end | Its operation's share is too small, or integration overhead offsets it |
| Measurements unreliable | Inconclusive |
| Reliable, no improvement | Those approaches did not help under these conditions (not "impossible") |

## Related work (to compare against, not to claim novelty over)

ML.ENERGY Benchmark (NeurIPS D&B 2025); DynamoLLM (HPCA 2025); throttLL'eM (arXiv 2408.05235); Energy Considerations of LLM Inference (ACL 2025); Characterization of Request and Token Energy Costs (IISWC 2026); AdaptShift (arXiv 2611.41045, preprint); The Illusion of Power Capping in LLM Decode (arXiv 2605.11999: clock locking saves up to 32% of decode energy on H200); FlashAttention (NeurIPS 2022). Full notes are in `BASELINE_REVIEW.md`.

## Rules

- "Done" is the Phase 4 gate, the Phase 5 kernel result (positive or null), and the README.
- The trace, model, baseline version and judge do not change after they are frozen.
- Every session ends with a line in `worklog.md`. Each experiment entry has five parts: **hypothesis**, **change**, **predicted effect** (written before running), **measured result** (with the run_id), **interpretation**. Failed attempts are kept, with why a candidate was retained or rejected.
- If a lever shows nothing after one session, record the null result and move on.

## Laptop-pilot deviations (recorded 2026-12-09)

These are the agreed differences between this plan and the one-day laptop runbook in AGENTS.md. Each one is a
deliberate change, not drift. Results produced under them must name them in the README limits.

| Plan says | Laptop pilot does | Why |
|---|---|---|
| Energy: NVML total-energy counter, integrate `power.draw` at 10 Hz only if the counter is unavailable | Integrated 10 Hz instantaneous power is primary. The counter is recorded as a diagnostic only | Probed 2026-12-08: the counter is wrong on this RTX 4090 Laptop GPU (~172 W reported while the GPU drew ~4.7 W; ratio not constant). Re-check it on the H100 in Phase 7 |
| 3 repeats per run, mean and range | 3 repeats for the baseline and the final confirmed config. Single screening runs for lever sweeps and the autotune grid, marked `screen` | Fits the pilot into one day. A screening result is never reported as an improvement until `confirm` shows 3 passing repeats below the baseline range |
| FP8 weights via llm-compressor | vLLM online dynamic FP8 (`--quantization fp8`), then FP8 KV cache | Saves time and disk on the laptop. An llm-compressor checkpoint is a follow-up if FP8 shows a win |
| Prefill-only and decode-only clock experiments | Optional, run if time allows (`tune.sweep lever phase`) | Time. If skipped, the README says so |
| One trace | Two traces of the same 200 questions. **Primary 1.5 req/s**, **secondary 3 req/s** (`workload.json`) | Rate chosen 2026-12-10, after both baselines and before any judged lever sweep (disclosed). The winner is re-checked at 3 req/s against its own baseline |
| Judge energy tolerance unspecified | `ENERGY_TOL` = 1e-4, an accounting tolerance (not sensor accuracy); the judge ranks on its own integral | The busy-only cheat omits only ~0.07–0.12% on these traces (BASELINE_REVIEW #4) |
| Kernel as a stretch goal | The kernel is central (Phase 5) | Mentor feedback 2026-12-10 |
| vLLM version | 0.35.0, tag `v0.35.0` = commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`; x86_64 wheel sha256 `c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b` | Released 2026-12-08; pinned and never upgraded |
