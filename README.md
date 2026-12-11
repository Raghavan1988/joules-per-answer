# Joules per correct answer

This project studies how to reduce GPU energy used for LLM inference while keeping answer quality and response time within fixed limits.

My main focus is a custom Triton kernel for the decode stage of inference. I want to measure the additional energy saving from this kernel after tuning the settings already available in vLLM. The project includes a measurement harness, a separate judge, and a tuner to make this comparison reproducible.

**Current status:** Baseline measurements are available at two request rates. Kernel profiling, implementation, and evaluation are planned. No energy saving from a custom kernel has been demonstrated yet.

## Research question

How should the decode kernel and GPU clock be chosen together to reduce energy without exceeding the allowed quality and latency limits?

A lower power reading does not always mean lower energy. The GPU may run for longer and use the same energy, or even more. Similarly, a faster kernel in a small benchmark may not improve the complete inference workload.

I will measure both the individual kernel and its effect inside vLLM. The aim is to explain which change helps, how much it helps, and where it stops helping.

## Main metric

```text
Joules per correct answer = total GPU energy during replay / number of correct answers
```

The energy window starts at the origin of the request schedule and ends when the last response is received. It includes the idle time before the first request and any gaps between requests. Server startup, warm-up, and cooldown are outside this window.

Joules per output token is a supporting metric. It is not sufficient on its own because a configuration can look efficient per token while producing longer or less useful answers.

## What I will compare

| Configuration | Description | Purpose |
|---|---|---|
| A | Stock vLLM with the fixed baseline settings | Reference measurement |
| B | Best passing settings using existing vLLM features | Saving from configuration tuning |
| C | The same settings as B, with the custom Triton kernel | Additional saving from the kernel |

With `E` representing mean joules per correct answer:

```text
Settings saving = 1 - E_B / E_A
Kernel saving   = 1 - E_C / E_B
Combined saving = 1 - E_C / E_A
```

**The additional kernel saving is the main result.** Settings remain unchanged between B and C. Any further tuning after adding the kernel will be reported separately.

The settings under study include GPU clocks, maximum scheduled sequences, FP8 weights and KV cache, and speculative decoding. These are existing controls. They provide the comparison point for the kernel contribution.

## Measurement and judge

```mermaid
flowchart LR
    T[Fixed request trace] --> V[vLLM serving]
    V --> O[Saved answers and timings]
    P[GPU power sampler] --> S[Saved power samples]
    T --> J[Independent judge]
    O --> J
    S --> J
    J --> U[Tuner selects passing configurations]
    U --> V
```

The harness starts a fresh vLLM server for each run. This prevents a previous replay from filling the prefix cache for the next run. It sends warm-up requests, waits for the required starting temperature, and replays requests on the fixed arrival schedule.

GPU energy is calculated by integrating instantaneous power samples collected at 10 Hz. The NVML total-energy counter is retained as a diagnostic because it has shown inconsistent readings on this laptop.

The judge recomputes metrics from saved answers, timings, the trace, and power samples. It does not accept the summary metrics as evidence. It runs separately from the tuner and imports no project code.

| Check | Requirement |
|---|---|
| Quality | Accuracy must be no more than one percentage point below the baseline mean |
| Latency | The p95 response time must be at most 1.25 times the baseline mean p95 |
| Answer length | Mean output tokens must be at least 95% of the baseline mean |
| Energy scope | Reported energy must cover the complete replay window within the accounting tolerance |
| Integrity | Trace, request schedule, prompt identity, request coverage, samples, and experiment identity must be valid |

The energy accounting tolerance is not a claim about sensor accuracy. Honest configurations are ranked using the integral calculated by the judge.

The judge and experiment identity are frozen before tuning. The tuner may call the judge as a separate process, but it may not edit it. This protects against invalid workload changes and misleading summaries. It does not protect against deliberate fabrication of raw files by a compromised measurement system.

## Kernel work

The kernel target will be selected from profiling of the actual decode path. Possible directions include reducing repeated memory reads, avoiding intermediate tensors, fusing adjacent operations, or specialising an operation for the observed input shapes.

Before implementing a candidate, I will check whether the existing backend already performs the proposed optimisation and whether the operation contributes enough to the full workload. Enabling FP8 KV cache alone is a settings change, not a custom kernel contribution.

Evaluation will include:

- Numerical correctness against the existing operation.
- Kernel latency and energy on representative inputs.
- Integration into the active vLLM execution path.
- Whole-run energy, answer quality, and latency with the kernel enabled.
- Comparisons with individual changes removed to identify the source of the saving.
- Held-out questions and input shapes, with evaluation rules fixed before seeing the results.

Failed attempts and null results will be retained in the worklog.

## Baseline results

The initial measurements use Qwen3-4B on an NVIDIA GeForce RTX 4090 Laptop GPU. The engine version is pinned to vLLM 0.35.0 in [requirements.lock](requirements.lock). Requests use greedy decoding, a fixed seed, and thinking disabled.

Both workloads contain the same 200 GSM8K test questions with Poisson arrivals and an output limit of 512 tokens. Each baseline has three measured runs.

| Request rate | Mean J/correct | Minimum to maximum J/correct | Mean accuracy | Mean run p95 latency |
|---|---:|---:|---:|---:|
| 1.5 requests/s | 90.21 | 89.94 to 90.68 | 89.83% | 7.34 s |
| 3 requests/s | 47.11 | 46.92 to 47.41 | 90.33% | 9.14 s |

Sources: [lower-rate baseline records](results/baseline_r1.5.jsonl) and [higher-rate baseline records](results/baseline.jsonl). Values are means of the per-run measurements, including the mean of the per-run p95 values.

The lower request rate is the primary workload in [workload.json](workload.json). It was selected after observing both baselines and before a judged lever sweep. The higher rate is the secondary workload for checking whether a selected improvement also holds under a different load.

These are baseline results, not optimisation results. Similar power at both rates does not establish maximum serving capacity. See [baseline_report.md](baseline_report.md) for the measurements and their limits.

## Reproduce the checks

Run commands from the repository root. Use a project virtual environment and the pinned dependencies.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.lock

python -m pytest -q

python -m judge.judge \
  --baseline results/baseline_r1.5.jsonl \
  --candidates results/baseline_r1.5.jsonl
```

The tests are CPU-only. The judge uses the Python standard library and can check saved runs without a GPU. It needs the raw files referenced by each record. After judge freeze, use the baseline belonging to the frozen experiment.

New GPU measurements also require the model files, supported NVIDIA drivers, and permission for clock control. Only one GPU experiment should run at a time. Do not regenerate the trace or change the pinned environment after freeze without establishing a new baseline.

## Repository layout

| Path | Purpose |
|---|---|
| `harness/` | Server lifecycle, request replay, GPU controls, grading, and energy sampling |
| `judge/` | Independent checks and experiment freeze |
| `tune/` | Settings search, selection, confirmation, and reporting |
| `trace/` | Request traces and their generation script |
| `results/` | Append-only run records and saved raw evidence |
| `tests/` | CPU tests for measurement logic, integrity, and lifecycle handling |
| `workload.json` | Primary and secondary trace and baseline paths |
| [worklog.md](worklog.md) | Changes, predictions, measurements, and interpretation |

## Scope and limitations

This is an ongoing study on one laptop GPU, one model, and a small question set. The results do not directly transfer to data-centre GPUs or production traffic.

The metric covers GPU energy during replay. It excludes host CPU energy, other system components, and facility cooling. Close agreement between the harness and judge does not independently calibrate the power sensor.

Screening configurations use single runs. Final claims require repeated measurements. The planned FP8 experiments use online quantisation. Prefill and decode phase experiments are optional and will be identified separately if performed.

A passing judge means the measured result satisfies the stated limits on the evaluated workload. It is not proof that answer quality is unchanged for every task.

## Related work

Energy-aware inference and configuration tuning already have substantial prior work. This project aims to measure an additional kernel contribution against a tuned reference.

- [ML.ENERGY Benchmark](https://arxiv.org/abs/2505.06371): inference energy measurement and automated optimisation.
- [DynamoLLM](https://arxiv.org/abs/2408.00741): energy-aware configuration of inference clusters under latency requirements.
- [The Illusion of Power Capping in LLM Decode](https://arxiv.org/abs/2605.11999): phase-aware measurements and GPU clock control.
- [FlashAttention](https://arxiv.org/abs/2205.14135): reducing memory transfers in exact attention.
- [Characterization of Request and Token Energy Costs](https://arxiv.org/abs/2608.28044): the distinction between request energy and token-normalised energy.
