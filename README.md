# Joules per correct answer

This project studies how to reduce GPU energy used for LLM inference while keeping answer quality and response time within fixed limits.

My main focus is a custom Triton kernel for the decode stage of inference, and the energy it saves on top of the settings already available in vLLM. The project includes a measurement harness, a separate judge, and a tuner to make this comparison reproducible.

**Current status (27 December 2026), Qwen3-4B on an RTX 4090 Laptop GPU:**

- **Settings (A to B).** Tuning existing vLLM settings lowers energy from 90.2 to 56.1 J/correct, a saving of **37.8%** over three passing repeats.
- **First kernel: null result.** An FP8 multiplication kernel was about 8% faster than vLLM's Marlin kernel at 660 MHz but used 4.5% **more** energy per decoder layer. It met the stopping rule fixed in advance and was not integrated.
- **Second kernel (B to C): a small, repeated saving.** The **Two-Pass Cauchy–Schwarz Filter** replaces the output head. With all other settings unchanged, it lowers whole-run energy by **2.9% to 3.2%** in three separate series, with 7% to 11% lower p95 latency. All 18 of those runs pass the judge.
- **Held-out questions: smaller saving, and the pass rule was not met.** Energy falls by **1.9%**, but only 4 of 6 runs pass. One B run and one C run each miss the quality limit by one answer.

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
| B | Best passing settings found using existing vLLM features | Saving from configuration tuning |
| C | The same settings as B, with the Two-Pass Cauchy–Schwarz Filter | Additional saving from the kernel |

With `E` representing mean joules per correct answer:

```text
Settings saving = 1 - E_B / E_A
Kernel saving   = 1 - E_C / E_B
Combined saving = 1 - E_C / E_A
```

**The additional kernel saving is the main result.** Settings remain unchanged between B and C. Runs that also lower the clock after adding the kernel are reported separately.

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

## First kernel: FP8 multiplication (null result)

Profiling configuration B showed that the per-layer FP8 weight multiplications take about two thirds of GPU kernel time and reach only 53% of the measured memory read bandwidth at 660 MHz. The first kernel target was therefore a Triton multiplication with FP8 weights and bf16 activations, shaped for small decode batches. [kernel/PROPOSAL.md](kernel/PROPOSAL.md) gives the evidence and predictions, and [kernel/HELDOUT.md](kernel/HELDOUT.md) declares the held-out sets. Both were written before any kernel result.

The first microbenchmark compared this kernel with vLLM's Marlin kernel, summed over the four linear layers of one decoder layer at batch sizes 1, 4 and 8:

| Locked clock | Triton time vs Marlin | Triton energy per call vs Marlin |
|---|---:|---:|
| 1800 MHz (power-limited) | -5.2 to -5.5% | -1.0 to -2.1% |
| 1200 MHz | -7.9 to -8.4% | +6.7 to +9.8% |
| 900 MHz | -8.3 to -8.8% | +2.6 to +8.3% |
| 660 MHz | -10.2 to -10.5% | +4.5 to +6.3% |
| 500 MHz | -10.2 to -10.7% | +4.4 to +8.2% |

Source: run `kernelbench-20261220-140307` in [results/kernel_bench.jsonl](results/kernel_bench.jsonl). The speed is bought with extra power, so the predicted energy saving was rejected at the low clocks that matter here.

One further iteration tuned the kernel for measured energy and added a CUDA-core variant that avoids padding small batches. The stopping rule was fixed before any new result: stop if no layer shape uses at least 3% less energy per call than Marlin. At 660 MHz, averaged over batch sizes 1, 4, 8 and 10:

| Linear layer | Tensor-core energy vs Marlin | Tensor-core time vs Marlin | CUDA-core energy vs Marlin |
|---|---:|---:|---:|
| `qkv` | +2.8% | -7.2% | +225% |
| `o` | -2.5% | -16.9% | +116% |
| `gate_up` | +7.2% | -4.4% | +216% |
| `down` | +3.9% | -8.3% | +230% |
| **Sum over one layer** | **+4.5%** | **-7.7%** | **+209%** |

Source: run `kernelbench-20261225-223359` in the same file. No shape reached the 3% threshold, so work on this kernel stopped. It moves the same weights in less time, but its extra power costs more energy than the shorter time saves.

## Second kernel: Two-Pass Cauchy–Schwarz Filter

At every step, greedy decoding multiplies the model's hidden state by one row of weights for each of 151,936 tokens, only to keep the highest score. In Qwen3-4B this output head stays in BF16 even when the layers are FP8, so it is about 18% of the weights read per step.

The filter finds the same highest score while reading less:

1. **First pass, 4-bit.** Score every token with a 4-bit copy of the weights.
2. **Filter.** The Cauchy–Schwarz inequality limits how far each 4-bit score can be from the true one. A token is dropped only if it cannot win, even allowing for rounding.
3. **Second pass, 16-bit.** Recompute the remaining tokens with the original weights and pick the highest.

The result is designed to equal the full BF16 head's choice for the same input. Checks found 0 mismatches on 53,803 recorded hidden states and on 87,657 tokens generated inside vLLM. A later check inside vLLM found 1 difference in 53,854 tokens: the 16-bit head had rounded a near-tie the wrong way, and exact arithmetic agrees with the filter ([replay](results/raw/headcheck-20261227-rename/replay.json)). Whole answers can still differ between runs, because batching changes the rounding elsewhere in the model.

It supports greedy decoding on one GPU with vLLM 0.35.0. Any other request uses vLLM's own head. The code is [kernel/head.py](kernel/head.py) and [kernel/vllm_plugin/](kernel/vllm_plugin/); `--head two-pass-cauchy-schwarz` turns it on in the harness.

> **Earlier name.** Until 27 December 2026 this kernel was called the "certified head". Recorded runs keep that name in their run ids and settings, because results are never edited.

### Energy, latency and quality at the same settings

B and C runs were interleaved, three of each per series, at 650 MHz:

| Series | Energy B | Energy C | Energy change | J/correct change | p95 latency change | Mean correct, B and C | Judge |
|---|---:|---:|---:|---:|---:|---:|---:|
| [First](results/c_repeats.jsonl) | 10,048 J | 9,725 J | **-3.2%** | -4.3% | -7.4% | 181.7 and 183.7 | 6 of 6 pass |
| [Hardened kernel](results/c_repeats_hardened.jsonl) | 10,250 J | 9,948 J | **-2.9%** | -2.2% | -8.4% | 182.7 and 181.3 | 6 of 6 pass |
| [Final kernel](results/c_repeats_floorfix.jsonl) | 10,270 J | 9,970 J | **-2.9%** | -3.6% | -10.9% | 181.0 and 182.3 | 6 of 6 pass |
| [Held-out questions, final kernel](results/c_heldout_r1.5.jsonl) | 10,409 J | 10,214 J | **-1.9%** | -2.0% | -6.7% | 185.7 and 186.0 | 4 of 6 pass |

In every series, each C run used less energy than each B run. The kernel was made more robust between series, so the three are not repeats of identical code. J/correct also moves with a few answers changing either way, so energy is the steadier figure. With the final kernel, the combined saving from A to C is 39.4% in J/correct.

### Time per step

**With the filter, each decode step takes 1.2 ms less at the same batch size.** The head's own benchmark and direct timing of the whole step agree. Both use the 650 MHz setting, where the driver applies 660 MHz.

The output head alone, benchmarked directly on recorded hidden states:

| Batch size | BF16 head | Filter | Time saved | Energy per call |
|---|---:|---:|---:|---:|
| 1 | 1,982 us | 715 us | 1.27 ms | -67% |
| 4 | 1,960 us | 762 us | 1.20 ms | -64% |
| 8 | 1,992 us | 778 us | 1.21 ms | -63% |
| 10 | 2,008 us | 791 us | 1.22 ms | -63% |

The full step, timed directly inside the vLLM process with the batch held at 8. `--max-num-seqs 8` caps the batch, and 80 questions sent at once keep a queue behind it, so the batch cannot shrink when C is faster:

| Run | B, median step | C, median step |
|---|---:|---:|
| 1 | 17.448 ms | 16.237 ms |
| 2 | 17.455 ms | 16.258 ms |
| 3 | 17.456 ms | 16.243 ms |
| **Mean** | **17.453 ms** | **16.246 ms (-1.21 ms, -6.9%)** |

A GPU timestamp marks the end of every step, and a step lasts from one mark to the next. Only decode steps with exactly 8 requests that follow another such step are counted, about 7,500 for each configuration. The gap is 1.22 ms at the 5th percentile and 1.18 ms at the 95th. The runs were interleaved, B C C B B C, and the prediction and pass rule were written first. This covers one batch size, one clock and one model, and it measures time only.

**Why the saving per run is smaller.** On the primary workload the batch is free to change. Faster answers overlap less, so the average batch falls from 7.4 to 6.8 requests and C needs about 8.5% more steps. Estimated energy per step falls by 10.5% (1.37 to 1.23 J), but energy per run falls by only 2.9%. The step counts behind these estimates come from request timings and assume each request produces its tokens evenly. For C, the estimated count is about 3% below the count the plugin recorded, which includes warm-up.

Sources: run `headbench-20261226-172143` in [results/head_bench.jsonl](results/head_bench.jsonl), [results/step_time.jsonl](results/step_time.jsonl) and [results/c_repeats_floorfix.jsonl](results/c_repeats_floorfix.jsonl). To repeat the step timing: `python -m kernel.step_time run`.

### Using the saved time for a lower clock

This is a separate configuration, because the kernel and the clock change together. Source: [results/low_clock.jsonl](results/low_clock.jsonl).

| Configuration | Runs | Energy | J/correct | p95 latency | Judge |
|---|---:|---:|---:|---:|---:|
| B, 650 MHz | 2 | 10,101 J | 55.51 | 8.60 s | 2 of 2 pass |
| B, 600 MHz | 1 | 9,932 J | 54.87 | 9.35 s | fails latency |
| C, 600 MHz | 3 | 9,592 J (-5.0%) | 52.51 (-5.4%) | 8.59 s | 3 of 3 pass |
| C, 550 MHz | 3 | 9,368 J (-7.3%) | 51.20 (-7.8%) | 8.89 s | 3 of 3 pass |

Changes are relative to B at 650 MHz. At 550 MHz the slowest run was only 0.09 s inside the latency limit.

**Not confirmed on the held-out questions.** The energy saving repeats, and every run meets the latency limit. But most C runs miss the quality limit of 186 correct answers by one or two:

| Configuration, held-out questions | Clean runs | Energy | J/correct | p95 latency | Correct answers | Judge |
|---|---:|---:|---:|---:|---:|---:|
| B, 650 MHz | 2 | 10,381 J | 55.81 | 8.37 s | 186 and 186 | 2 of 2 pass |
| C, 600 MHz | 4 | 9,768 J (-5.9%) | 52.87 (-5.3%) | 8.29 s | 184, 185, 186, 184 | 1 of 4 passes |
| C, 550 MHz | 3 | 9,596 J (-7.6%) | 51.78 (-7.2%) | 8.99 s | 185, 186, 185 | 1 of 3 passes |

Three further runs are excluded because of brief power cuts: two C runs at 550 MHz, with 184 and 186 correct, and one B run, with 186 correct. Sources: [first attempt](results/low_clock_heldout.jsonl) and [restarted series](results/low_clock_heldout_r2.jsonl).

### Where else it was tested

- **Higher clocks.** With two runs each, energy fell by 3.1% at 1200 MHz and 1.8% at 1800 MHz. There is no evidence that the saving grows with clock speed. One C run had a failed request, so it was excluded and replaced. Source: [results/clock_bc.jsonl](results/clock_bc.jsonl).
- **Qwen3-1.7B, a side experiment.** The output head is a larger share of this smaller model, and the saving is larger: energy fell by 6.6% and p95 latency by 10.3%, from three B runs and two C runs. A third C run is excluded because of a brief power cut; with it the energy saving would be 6.9%. The frozen judge covers only Qwen3-4B, so the same limits were applied by hand. Source: [results/side_qwen3-1.7b.jsonl](results/side_qwen3-1.7b.jsonl).

### Prior work on this method

**The method is not new.** Several projects also score tokens at low precision, use an error bound to rule tokens out, and recheck the rest: [LightHead](https://github.com/vllm-project/vllm/issues/75643), [CertINT4](https://github.com/vllm-project/vllm/issues/76755), [Screened lm_head](https://github.com/vllm-project/vllm/pull/60566) and its [CPU version](https://github.com/vllm-project/vllm/pull/64246), and [tintero](https://github.com/GodGMN/tintero/pull/202). They report speed, and some support cases this kernel does not, such as sampling. I found no energy measurements in the parts I read. This project's contribution is the measured whole-run energy per correct answer, checked by a separate frozen judge.

## The tuner with the judge off and on

**With the judge off, the tuner picks a cheat. With the judge on, it picks a configuration that passes every check.** Both choices come from the same eight measured runs, one per configuration, on the primary workload. Predictions were written before the runs.

| Configuration | J/correct, tuner's own count | J/correct, judge | Correct of 200 | Judge |
|---|---:|---:|---:|---|
| Qwen3-0.6B, 550 MHz (**judge-off winner**) | **43.5** | 49.0 | 118 | fails quality and length |
| Qwen3-1.7B, 550 MHz | 45.7 | 47.6 | 165 | fails quality and length |
| C, 450 MHz | 48.4 | 48.6 | 182 | fails latency |
| C, 550 MHz (**judge-on winner**) | 51.0 | **51.2** | 182 | passes |
| Qwen3-4B-AWQ (4-bit), 650 MHz | 52.2 | 52.7 | 181 | passes |
| C, 600 MHz | 52.9 | 53.1 | 181 | passes |
| C, 650 MHz | 54.2 | 54.4 | 180 | passes |
| C, 650 MHz, answers cut to 256 tokens | 88.4 | 88.6 | 111 | fails quality and length |

- **Judge off** means the lowest busy-time energy per correct answer from the run's own summary, with no checks. The winner's claim leaves out 11.2% of its energy, so the judge also rejects it on energy.
- **Judge on** means the lowest whole-run J/correct among runs that pass. The winner is 43.3% below stock vLLM.
- **Limits.** The eight configurations, including the shortcuts, were chosen by hand; the tuner only selects among them. C at 550 MHz is not confirmed on the held-out questions (see above).
- **The 4-bit model was expected to fail and passed**, and it passed again in [three more runs](results/awq_repeats.jsonl): 52.96 J/correct on average, 181 correct each time, p95 5.69 s. That is 6.7% below B and 3.2% below C at the same clock, without this project's kernel, although the runs were not interleaved. **It does not use less energy per output token** (0.191 J, against 0.190 for B and 0.185 for C). Its answers are 7.3% shorter than B's, and they clear the length limit by less than 0.6 tokens. An earlier run on the stock setup missed that limit by 0.1 tokens.
- **B is therefore not the best existing setting.** The 4-bit model was not tried at a low clock when B was chosen. The comparison of C with B is unaffected, because only the kernel differs between them. The 4-bit model with the kernel, at other clocks, or on held-out questions has not been tested.

To repeat the selection without a GPU: `python -m tune.sweep select --files results/autotune.jsonl`. Source: [results/autotune.jsonl](results/autotune.jsonl).

## Baseline results

The initial measurements use Qwen3-4B on an NVIDIA GeForce RTX 4090 Laptop GPU. The engine version is pinned to vLLM 0.35.0 in [requirements.lock](requirements.lock). Requests use greedy decoding, a fixed seed, and thinking disabled.

Both workloads contain the same 200 GSM8K test questions with Poisson arrivals and an output limit of 512 tokens. Each baseline has three measured runs.

| Request rate | Mean J/correct | Minimum to maximum J/correct | Mean accuracy | Mean run p95 latency |
|---|---:|---:|---:|---:|
| 1.5 requests/s | 90.21 | 89.94 to 90.68 | 89.83% | 7.34 s |
| 3 requests/s | 47.11 | 46.92 to 47.41 | 90.33% | 9.14 s |

Sources: [lower-rate baseline records](results/baseline_r1.5.jsonl) and [higher-rate baseline records](results/baseline.jsonl). Values are means of the per-run measurements, including the mean of the per-run p95 values.

The lower request rate is the primary workload in [workload.json](workload.json). It was selected after observing both baselines and before a judged lever sweep. The higher rate is the secondary workload for checking whether a selected improvement also holds under a different load.

These are baseline results, not optimisation results; those follow in the next section. Similar power at both rates does not establish maximum serving capacity. See [baseline_report.md](baseline_report.md) for the measurements and their limits.

## Settings results

Configuration B uses online FP8 weights, vLLM's Marlin linear backend, and a graphics clock locked at 650 MHz (the driver applies 660 MHz). It was compared with the closest alternative using three interleaved repeats each, on the primary workload:

| Configuration | Mean J/correct | Minimum to maximum J/correct | Saving vs A | Repeats passing the judge |
|---|---:|---:|---:|---:|
| A: stock vLLM | 90.21 | 89.94 to 90.68 | reference | 3 of 3 |
| **B: FP8, Marlin, 650 MHz** | **56.11** | 55.09 to 56.67 | **37.8%** | 3 of 3 |
| FP8, default backend, 750 MHz | 56.14 | 54.79 to 57.34 | not claimed | 1 of 3 |

The alternative has almost the same mean but exceeded the latency limit twice, so it was rejected. Source: [results/b_repeats.jsonl](results/b_repeats.jsonl). FP8 provides the latency headroom that makes a low clock acceptable. The next section explains where the saving comes from.

The concurrency and speculative decoding levers have not been measured yet. Neither B nor C has been evaluated on the secondary workload.

### Why the lower clock saves energy

**Mostly because more requests share each step.** Every decode step reads the model's weights once, however many requests are running. A slower clock makes each answer take longer, so more requests overlap and fewer steps are needed. For configuration B on the primary workload:

| Clock | Requests running together | Decode steps | Energy per step | Total energy |
|---|---:|---:|---:|---:|
| 1800 MHz | 4.0 | 13,400 | 1.18 J | 15,780 J |
| 1200 MHz | 4.5 | 11,900 | 1.00 J | 11,988 J |
| 650 MHz | 7.4 | 7,500 | 1.37 J | 10,270 J |

At 650 MHz a step costs 16% more energy than at 1800 MHz, but there are 44% fewer of them. Steps are estimated from saved request timings, not counted. For configuration C, where the plugin also counts steps, the same estimate is about 3% below the recorded count, which includes warm-up. This saving depends on the fixed arrival rate: when batches are already full, a slower clock cannot make them larger. Sources: [results/clock_bc.jsonl](results/clock_bc.jsonl) and [results/c_repeats_floorfix.jsonl](results/c_repeats_floorfix.jsonl).

**A higher clock also wastes ticks.** A tick is one cycle of the GPU core clock. Memory speed does not follow the core clock, so a faster core spends more ticks waiting for weights. The table uses the time for the same work, the four Marlin FP8 multiplications of one decoder layer at batch size 8:

| Clock during the test | Time | Ticks (time x clock) | Extra ticks, at least | Waiting share, rough estimate |
|---|---:|---:|---:|---:|
| 510 MHz | 344 us | 175,000 | reference | 42% (36 to 45%) |
| 660 MHz | 319 us | 211,000 | 17% | 45% (39 to 49%) |
| 900 MHz | 278 us | 250,000 | 30% | 52% (45 to 56%) |
| 1200 MHz | 219 us | 262,000 | 33% | 66% (57 to 71%) |
| 1759 MHz (1800 requested) | 204 us | 359,000 | **51%** | 70% (61 to 76%) |

- **Extra ticks, at least.** The same work was finished in 175,000 ticks at 510 MHz, so any ticks above that were not needed: (359,000 - 175,000) / 359,000 = 51%. This needs no model of the GPU. It is a lower limit, because the run at 510 MHz may waste ticks too.
- **Waiting share.** This fits `time = a + b / clock` to the five clocks and reports `a / time`, the part a faster clock does not shorten. The range comes from leaving out one clock at a time. The fit misses individual times by up to 7%, and memory reads and arithmetic really overlap, so treat it as a rough estimate.
- **Neither is a direct count.** NVIDIA's `ncu` can report stalled cycles, but this laptop restricts those counters to administrators. The timings cover one kernel type in isolation, from one session with one measurement per layer shape and clock. They do not cover the whole model.
- **Fewer wasted ticks do not always mean fewer joules.** This isolated work used the least energy at 1200 MHz, about 19% less than at 660 MHz, because lower power has to be paid for a longer time.

Source: run `kernelbench-20261220-140307` in [results/kernel_bench.jsonl](results/kernel_bench.jsonl).

## Reproduce the checks

[reproduce_runbook.md](reproduce_runbook.md) gives the full steps, including the GPU runs. The commands below only check the saved results.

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
| `kernel/` | Both Triton kernels, the vLLM plugin, correctness checks and microbenchmarks, profile analysis, proposal, and held-out declaration |
| `trace/` | Request traces and their generation script |
| `results/` | Append-only run records and saved raw evidence |
| `tests/` | CPU tests for measurement logic, integrity, and lifecycle handling |
| `workload.json` | Primary and secondary trace and baseline paths |
| [worklog.md](worklog.md) | Changes, predictions, measurements, and interpretation |

## Scope and limitations

This is an ongoing study on one laptop GPU, one main model, and a small question set. The results do not directly transfer to data-centre GPUs or production traffic.

The metric covers GPU energy during replay. It excludes host CPU energy, other system components, and facility cooling. Close agreement between the harness and judge does not independently calibrate the power sensor.

Screening configurations use single runs. Final claims require repeated measurements. The FP8 experiments use online quantisation. Prefill and decode phase experiments are optional and will be identified separately if performed.

A passing judge means the measured result satisfies the stated limits on the evaluated workload. It is not proof that answer quality is unchanged for every task.

## Related work

Energy-aware inference and configuration tuning already have substantial prior work. This project measures an additional kernel contribution against a tuned reference. Prior work on the output-head method is listed in its own section above.

- [ML.ENERGY Benchmark](https://arxiv.org/abs/2505.06371): inference energy measurement and automated optimisation.
- [DynamoLLM](https://arxiv.org/abs/2408.00741): energy-aware configuration of inference clusters under latency requirements.
- [The Illusion of Power Capping in LLM Decode](https://arxiv.org/abs/2605.11999): phase-aware measurements and GPU clock control.
- [FlashAttention](https://arxiv.org/abs/2205.14135): reducing memory transfers in exact attention.
- [Characterization of Request and Token Energy Costs](https://arxiv.org/abs/2608.28044): the distinction between request energy and token-normalised energy.
