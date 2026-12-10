# Joules per correct answer

An energy-tuned LLM inference setup with a judge it can't cheat.
Developed and tested on a laptop RTX 4090.

## Project description

**Problem.** Inference engines are tuned for speed, not energy. Nobody reports joules per answer, and an optimiser told to minimise joules will cheat: shorter answers, lower quality, slow serving, or leaving idle power out of the count.

**What this project builds.**

1. A measurement harness that reports GPU energy per correct answer for a fixed request trace.
2. A fixed judge that rejects any configuration that wins by cheating.
3. An autotuner that searches energy levers (GPU clocks, concurrency, FP8, speculative decoding) and keeps a configuration only if the judge passes it.
4. A demonstration of the optimiser cheating with the judge off, and being caught with it on.

**Metric.** Joules per correct answer = whole-run GPU energy (idle included) ÷ number of answers the judge marks correct.

**Target.** At least 35% fewer joules per correct answer than stock vLLM on the same GPU, model and trace, with the judge passing. Stretch: 50%.

**Role of the laptop.** The laptop 4090 is the development and test rig. Everything in this plan runs on it. Laptop numbers do not transfer to data-centre GPUs, so the final headline number should be re-measured on a rented H100 (Phase 6, optional for the laptop pilot).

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

### Phase 4: Autotuner and cheat demo (1–2 days)

- Simple search (grid or greedy) over clocks, concurrency, FP8 on/off, speculative decoding on/off, plus two "cheat" knobs: `max_tokens` and quantization level.
- Run once with the judge off and once with it on.

**Gate:** two results. Judge off: the tuner's "best" config and which cheats it used. Judge on: the best honest config and its saving against baseline.

### Phase 5: Write-up (1 day)

- README: the problem, one diagram, one results table, the cheat demo, limits (laptop GPU, one model, one trace).
- One draft, one critique, publish.

### Phase 6 (after the laptop pilot): port to H100

- Rent a bare-metal or full-passthrough H100.
- Re-run Phases 0–4 with real power caps, Qwen3-8B, and prefill and decode on separate GPUs if cap switching is slow.

### Stretch: one kernel tuned for joules

One small Triton kernel on the decode path, autotuned with measured energy as the objective instead of time. Only start this after Phase 4's gate passes.

## Rules

- "Done" is the Phase 4 gate plus the README.
- The trace, model, baseline version and judge do not change after they are frozen.
- Every session ends with a line in `worklog.md`.
- If a lever shows nothing after one session, record the null result and move on.

## Laptop-pilot deviations (recorded 2026-12-09)

These are the agreed differences between this plan and the one-day laptop runbook in AGENTS.md. Each one is a
deliberate change, not drift. Results produced under them must name them in the README limits.

| Plan says | Laptop pilot does | Why |
|---|---|---|
| Energy: NVML total-energy counter, integrate `power.draw` at 10 Hz only if the counter is unavailable | Integrated 10 Hz instantaneous power is primary. The counter is recorded as a diagnostic only | Probed 2026-12-08: the counter is wrong on this RTX 4090 Laptop GPU (~172 W reported while the GPU drew ~4.7 W; ratio not constant). Re-check it on the H100 in Phase 6 |
| 3 repeats per run, mean and range | 3 repeats for the baseline and the final confirmed config. Single screening runs for lever sweeps and the autotune grid, marked `screen` | Fits the pilot into one day. A screening result is never reported as an improvement until `confirm` shows 3 passing repeats below the baseline range |
| FP8 weights via llm-compressor | vLLM online dynamic FP8 (`--quantization fp8`), then FP8 KV cache | Saves time and disk on the laptop. An llm-compressor checkpoint is a follow-up if FP8 shows a win |
| Prefill-only and decode-only clock experiments | Optional, run if time allows (`tune.sweep lever phase`) | Time. If skipped, the README says so |
