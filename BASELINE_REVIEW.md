# Baseline review and research assessment

Written: 2026-12-10. Reviewer: Codex.

This report saves the baseline review delivered in chat on 2026-12-09 and the subsequent discussion of research outcomes, custom kernels, related literature, and industry relevance. It supplements [CODEX_REVIEW.md](CODEX_REVIEW.md), which contains the earlier repository-wide code review.

The baseline assessment concerns [baseline_report.md](baseline_report.md), its cited evidence commit `0acc0ce`, and the implementation inspected during that review. Validation results below describe that review session; this document-writing session did not rerun experiments or tests. Findings are not a certification of future code changes.

## Assessment

**The baseline measurements are reproducible and suitable to retain. Several interpretations need qualification, and experiment routing needs correction before selecting and freezing the lower-rate workload.**

The project has improved materially since the original review: schedule validation, failure handling, experiment identity, and evaluation of the actual busy-energy claim are now implemented more carefully. The work remains a measurement harness and tuning system around vLLM, not a custom inference engine. A custom GPU kernel is a proposed additional contribution, not an implemented result established by this review.

## Evidence checked

During the baseline review, I:

- Ran the project CPU suite: 127 passed, one skipped. The skipped check concerned the not-yet-frozen judge.
- Ran the judge on each baseline set against its own baseline. Both sets qualified and all six runs passed.
- Recomputed energy from saved samples and inspected output timings, overlapping request intervals, machine-state records, and trace contents.
- Confirmed that the two traces contain the same questions and differ only in arrival schedule.
- Tested the proposed tighter energy tolerance in memory without editing the judge: honest records remained passing and all six derived busy-only claims failed energy scope.
- Inspected the measurement, Phase 0 probe, and tuner paths relevant to the report.

No GPU measurement, clock change, trace modification, or freeze was performed during the review.

| Arrival rate | Mean J/correct | Minimum | Maximum | Maximum deviation from mean |
|---|---:|---:|---:|---:|
| 3 req/s | 47.111 | 46.921 | 47.413 | 0.640% |
| 1.5 req/s | 90.213 | 89.939 | 90.680 | 0.517% |

The table is calculated from these saved records, with the same mean-of-per-run J/correct convention used by the judge:

- [results/baseline.jsonl](results/baseline.jsonl): `baseline-20261209-210735-0c380e`, `baseline-20261209-210929-0c380e`, `baseline-20261209-211137-0c380e`.
- [results/baseline_r1.5.jsonl](results/baseline_r1.5.jsonl): `baseline-r1.5-20261209-212136-0c380e`, `baseline-r1.5-20261209-212450-0c380e`, `baseline-r1.5-20261209-212833-0c380e`.

These results establish repeatability over the observed runs. They do not establish absolute sensor accuracy, performance on other hardware, or an energy improvement from tuning.

## Baseline review comments

### 1. Power limiting does not establish throughput saturation

Sections 5 and 8 establish similar GPU power at different offered loads. They do not establish maximum serving capacity or that most energy at the lower load buys no throughput. Requests in flight include waiting and are not a direct measurement of GPU batch size.

Suggested wording:

> Power remains nearly unchanged when offered load is halved, increasing energy per correct answer. Whether clock tuning can reduce that energy while preserving latency remains to be tested.

Use “higher offered load” and “lower offered load” until capacity measurements justify “saturated” and quantify headroom. Do not infer recoverable energy savings merely from a high power reading.

### 2. Phase 0 J/token uses inconsistent measurement windows

In [harness/phase0_probe.py](harness/phase0_probe.py), `segment_stats()` excludes the settling interval from mean power, but includes that interval in token throughput. Token counters are read after command execution, while time denominators use command-issue timestamps.

The observed power reduction under clock locking still supports the Phase 0 hardware gate. The claim that J/token is flat with clock should be treated as preliminary, however, and should not be used to predict limited benefit for the higher-rate GSM8K workload.

Future probes should integrate energy and count tokens over exactly the same time interval. The saved probe's `load_errors` should be disclosed, with the explanation that the worklog attributes them to shutdown. The reported clock-transition delay describes the successful lower-clock transition, not every transition.

### 3. Choosing the lower arrival rate is acceptable for an exploratory pilot

Choosing after observing both baselines is acceptable if disclosed and if the claim remains workload-specific. Disclosure does not make the selection independent of the results: the proposed choice is informed by where savings appear easier to obtain.

My recommendation is to use the lower rate as the primary workload, then evaluate the selected configuration at the higher rate as a secondary robustness check against its own baseline. Merely publishing the higher-rate baseline would not establish that the improvement transfers.

The target need not be met at both rates unless the final claim spans both. Replace “before any lever was measured” with “before any judged lever sweep”: Phase 0 already measured clock interventions.

This recommendation is not authorization to freeze or overwrite either trace.

### 4. Tighten the accounting check without claiming greater sensor precision

The proposed energy tolerance of `1e-4` is defensible as a consistency requirement between the reported integral and the judge's recomputation of the same samples. In-memory testing during the review left all honest baseline records passing and rejected all six busy-only claims on energy scope.

Agreement between those calculations validates arithmetic and serialization. It does not validate the sensor's absolute accuracy. State that distinction explicitly, justify the tolerance through numerical error bounds and regression tests, and freeze it before tuning.

Prefer ranking honest candidates using the judge's recomputed integral, with reported energy retained as the claim under examination. This prevents the accepted reporting tolerance from becoming part of the optimization objective.

The baseline report's busy-only omission percentages are averages and should be labeled accordingly. At the higher rate, individual repeats differ noticeably in their small initial idle-energy contribution.

There is no need to replace the main workload with a much lighter load just to force a rejected cheat. A separately declared idle-gap experiment could illustrate a material omission. The existing traces primarily demonstrate a small accounting omission.

### 5. Similar observed accuracy is not proof of load independence

Replace “quality is load-independent, as expected with greedy decoding” with “aggregate accuracy was similar across the observed runs.” Online batching and scheduling can affect outputs even with greedy decoding; vLLM documents the distinction between seeded execution and batch-invariant reproducibility. [vLLM reproducibility documentation](https://docs.vllm.ai/en/latest/usage/reproducibility/).

Repeated runs of the same question set measure execution variability; they are not independent samples of benchmark generalization. Evaluate the final selected configuration on held-out questions before making a broader quality claim.

The current judge permits a predefined accuracy reduction. Therefore “within the quality tolerance on the evaluated workloads” is more accurate than an unconditional “without impacting quality.”

### 6. The window is appropriate for initialized serving

Schedule origin through the last response correctly includes the initial idle interval and any intervening gaps. The recorded endpoint matched the final response timestamp in the inspected baseline data.

Describe the scope as GPU energy during trace replay on an initialized server, excluding setup and post-run costs. In question 2 of the report, remove the statement that startup, warm-up, and cooldown costs are identical across configurations: quantization, compilation, warm-up behavior, and cooling can differ.

This metric does not measure total laptop energy or deployment-lifecycle energy.

### 7. Instantaneous power integration is reasonable, but absolute accuracy is uncalibrated

The saved counter discrepancies support not using that counter as the primary source for this pilot. NVIDIA distinguishes instantaneous and averaged power fields, consistent with the harness's explicit choice. [NVML device-query documentation](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html).

Agreement among NVML APIs is not an independent calibration. A wall-power measurement could provide a useful system-level cross-check, but includes CPU, display, fans, battery charging, and conversion losses. It cannot directly establish GPU-only energy without accounting for those components.

Before strong absolute-energy claims, examine sensitivity to sampling cadence and offset, along with a hardware cross-check where practical. Relative savings may still be useful, but their uncertainty should be assessed rather than inferred from the close agreement between software integrators.

### 8. Start-clock variation does not invalidate the baseline

The observed repeatability is reassuring despite differing initial clock observations. Equal GPU starting temperature, however, does not establish equal fan state or chassis heat. Final confirmation should interleave baseline and candidate runs and preserve temperature/clock trajectories.

I found no obvious harness behavior that explains away the sustained baseline power: warm-up is outside the measured interval, each run starts a fresh server, and requests overlap throughout essentially the entire serving period. The explanation involving small-batch inefficiency remains a hypothesis to test.

Use “high repeatability in these consecutive runs” rather than a general claim of stability across operating conditions.

### 9. Route the chosen trace and baseline consistently

At review time, [tune/sweep.py](tune/sweep.py) hardcoded `results/baseline.jsonl`, and the replay default in [harness/run.py](harness/run.py) was `trace/trace.jsonl`. Choosing and freezing the lower-rate baseline would not automatically redirect these paths.

Have the selected experiment determine both paths, preferably through the experiment manifest, before running the next phase. Preserve both existing result sets and traces; do not silently replace historical evidence.

### 10. Qualify the evidence-completeness claim

The historical counter probe, wake-up sensor glitch, and power-cap rejection are documented in the worklog, but their original probe evidence is not all present in the cited result files. Distinguish independently recomputable measurements from historical observations whose source is the session/worklog.

The report's main baseline tables are supported. The broader statement that everything can be verified from the cited evidence commit needs qualification.

## Intended research outcome

The main question is whether the same useful inference workload can be served with lower GPU energy while satisfying predefined quality and latency requirements, and what mechanism produces the improvement.

A successful claim would identify the model, GPU, workload, baseline, measurement boundary, quality tolerance, latency constraints, and measured saving. The mechanism matters: reduced memory traffic, elimination of redundant work, better batching, or a more efficient clock operating point.

Different negative outcomes mean different things:

| Outcome | Interpretation |
|---|---|
| Lower power but unchanged or higher total energy | Slower execution offsets the power reduction. |
| Lower energy but failed quality or latency | A trade-off exists, but it is not acceptable under the chosen constraints. |
| Configuration tuning helps but the custom kernel does not | The serving result succeeds; the kernel contribution is unproven. |
| Kernel energy improves but full inference does not | The operation contributes too little, or integration overhead offsets its saving. |
| Measurements are unreliable | The experiment is inconclusive. |
| Reliable measurements find no improvement across the tested approaches | Those approaches did not help under those conditions; this does not prove that energy optimization is impossible. |

Missing the planned saving target differs from finding no useful improvement. A smaller repeatable improvement can still be meaningful. A negative result needs careful measurements and a useful explanation to become a research contribution.

## What a custom kernel would add

The custom harness starts vLLM, schedules requests, measures energy, records evidence, and judges configurations. vLLM still performs model execution, batching, KV-cache management, and GPU kernel execution. Clock, concurrency, FP8, and speculation experiments are configuration tuning of that engine.

A custom kernel would replace or fuse a particular inference operation. It could save energy by reducing memory transfers, launch overhead, redundant computation, or execution time. It is not automatically a custom inference engine.

Kernel-level savings and inference-level savings are different quantities. If all other work stays unchanged:

> Whole-inference energy reduction = the optimized operation's share of total energy × its fractional energy reduction.

The operation's share includes all its executions across layers and tokens. Integration can alter that simple relationship through additional copies, conversions, scheduling changes, or earlier return to idle.

Profile before choosing the kernel. Validate its numerical correctness, representative input shapes, isolated energy, and integrated whole-trace energy. The decisive experiment is:

> Stock vLLM → best passing configuration using existing features → that configuration plus the custom kernel.

Only the last comparison isolates the kernel's contribution beyond ordinary tuning. Keep joules per correct answer primary and report joules per output token alongside it.

## Related literature

The following sources were consulted during the research discussion. Published savings are authors' reported results for their own configurations and baselines; they are not predictions for this repository.

| Source | Evidence | Implication |
|---|---|---|
| [ML.ENERGY Benchmark, NeurIPS D&B 2025](https://arxiv.org/abs/2505.06371) | An open-source inference-energy benchmark spanning model architectures and tasks, with cases exceeding 40% energy savings from automated configuration recommendations. | A direct comparison point for this harness; energy measurement and tuning are established work. |
| [DynamoLLM, HPCA 2025](https://iacoma.cs.uiuc.edu/iacoma-papers/hpca25_2.pdf) | Adjusts instance count, parallelism, and frequency; reports 52% average service-level energy savings while meeting latency objectives in the published version. | Demonstrates workload-aware cluster optimization. The result is not directly comparable to a single laptop GPU. |
| [throttLL'eM, SLO-aware GPU Frequency Scaling](https://arxiv.org/abs/2408.05235) | Predicts batch/KV-cache demand and adjusts frequency and instance size. The revised paper reports up to 43.8% lower energy versus NVIDIA Triton Server under SLOs. | A static clock sweep is simpler than existing adaptive frequency research. |
| [Energy Considerations of LLM Inference, ACL 2025](https://aclanthology.org/2025.acl-long.1563/) | Shows strong dependence on workload, framework, and hardware; reports up to 73% savings from unoptimized baselines. | Baseline strength and workload scope must accompany any savings claim. |
| [FlashAttention, NeurIPS 2022](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) | Reduces memory transfers through tiling while computing exact attention, with substantial performance improvements. | Supports the kernel mechanism, but is not evidence of a specific energy reduction for this project. |
| [Characterization of Request and Token Energy Costs, IISWC 2026](https://arxiv.org/abs/2608.28044) | Shows that token-normalized energy can decrease while request energy rises; evaluates context/output lengths and batching on H100/H200. | Supports reporting useful-answer/request energy alongside token energy. |
| [AdaptShift, November 2026 preprint](https://arxiv.org/abs/2611.41045) | Incorporates changing load and clock-transition delays, reporting up to 40.2% GPU-energy savings. Peer review was not established by the consulted source. | Particularly relevant to the measured clock-transition delay; the research frontier extends beyond fixed-frequency tuning. |

The assertion that nobody reports joules per answer should be removed or narrowed. Request-level energy measurement and energy-aware inference optimization already have substantial prior work. The frozen judge is useful engineering, but its existence alone does not establish research novelty.

## Relevance to Crusoe and Baseten

### Crusoe

Crusoe's October 2026 engineering article reports 26.9% lower GPU energy per output token, 17% higher throughput, and 14.2% lower power from inference-stack tuning on its evaluated B200 workload. It describes matched hardware/workloads and a full-server power cross-check. These are company-reported measurements, not independent validation. [Crusoe methodology and results](https://www.crusoe.ai/resources/blog/how-green-is-crusoes-inference-engine).

A useful contribution would improve that existing practice: a kernel with additional savings, better operating-point selection under changing demand, or more robust acceptance checks that expose misleading energy claims. Potential business benefits include less electricity for the same useful work, or greater useful capacity within a power budget. Transfer to Crusoe's infrastructure remains an experiment to perform, not an implication of success on the laptop.

### Baseten

Baseten explicitly describes custom kernels, fusion, memory optimization, and workload-specific runtime selection as part of its inference stack. [Baseten inference stack](https://www.baseten.co/resources/guide/the-baseten-inference-stack/).

Its production kernel article reports end-to-end latency reductions of 42.3% on Qwen-Image and 15.2% on FLUX.2 from combined model/kernel optimizations. It also warns that microbenchmark gains can disappear after integration. These are company-reported latency improvements, not measured energy reductions. [Baseten production kernel work](https://www.baseten.co/blog/agentic-kernels-in-production/).

This project could contribute an energy-aware acceptance criterion: whether an integrated implementation reduces whole-request energy while meeting correctness, quality, and serving latency requirements. It would need to add value beyond Baseten's existing optimized stack.

Energy savings do not automatically produce the same percentage financial saving. Under fixed GPU-hour billing, lower watts without lower required GPU-hours may not reduce the immediate compute bill. Higher throughput, fewer replicas, or shorter execution can provide a more direct cost benefit. Report financial and energy effects separately, using actual deployment economics if evaluated.

## Original recommended next steps — superseded in sequencing

The kernel-first addendum below supersedes the sequencing in this section. The measurement and validation requirements remain applicable.

1. Retain the measured baselines and revise the unsupported interpretations in baseline_report.md.
2. Resolve chosen-trace/baseline routing and define the primary workload before freeze.
3. Justify and test the accounting tolerance, then complete the real cheat gate and freeze under the project's approval rules.
4. Establish whether existing serving levers deliver an honest energy improvement.
5. Profile the best passing configuration before selecting a custom kernel target.
6. Test the kernel's incremental value beyond that tuned configuration.
7. Confirm on held-out questions, the secondary arrival rate, and production-class hardware before making broader claims.

A harness plus static tuning can make a strong engineering or replication project. A new integrated kernel or an explained interaction between kernel choice, frequency, and serving load could support a stronger research contribution. Whether that interaction is novel requires a more targeted literature comparison once the specific mechanism is identified.

The evidence supports continuing the project. It does not yet establish an energy-saving result or a custom-kernel contribution.

## Kernel-first research plan — mentor feedback and revised assessment

Added 2026-12-10, following Raj's feedback and the subsequent discussion. This section supersedes the earlier recommendation to defer kernel development until after settings tuning. It records a proposed research strategy, not completed experiments or a guarantee of publication. It does not change the judge, frozen inputs, or implementation.

### Central deliverable

Raj approved the direction but made the Triton kernel central to the capstone. Settings savings are the reference result; the additional saving from the custom kernel is the headline contribution. His cited prior work reports clock-based decode-energy savings on H200 under vLLM eager execution, reinforcing that settings-only optimization is already established. [The Illusion of Power Capping in LLM Decode](https://arxiv.org/abs/2605.11999).

The required comparison is:

| Configuration | Purpose |
|---|---|
| A: Stock vLLM | Original baseline |
| B: Best passing settings using existing implementations | Establish the settings-only improvement |
| C: The same settings plus the custom Triton kernel | Isolate the kernel's incremental contribution |

Let E_A, E_B, and E_C denote the mean whole-run joules per correct answer for those configurations. Report settings saving as `1 - E_B/E_A`, incremental kernel saving as `1 - E_C/E_B`, and combined saving as `1 - E_C/E_A`. Keep settings identical between B and C for this ablation. Report any subsequent joint retuning separately. Include joules per output token, numerical correctness, task quality, and latency alongside the primary metric.

The mentor's deadlines are December 28 for the demo and December 31 for final code and worklog. Integrate early enough to leave time for repeated measurements and documentation.

### Research question

> How should decode-kernel implementation and GPU clock frequency be selected together to minimize energy under latency and correctness constraints?

This is a candidate research question, not a claim that nobody has studied it. Novelty must be established against the closest papers and existing implementations after the specific operation and mechanism are identified.

The objective is to make a defensible contribution more likely. A positive kernel result or publication cannot be made highly probable before profiling and prior-work comparison. Strong engineering evidence is more controllable than either outcome.

### Next milestone: a profiling-backed kernel proposal

Before committing to implementation, produce a proposal containing:

- The actual backend and execution path used by the measured workload.
- The operation's contribution to execution time and measured or modeled memory traffic, with model assumptions stated. Do not equate time share with energy share without evidence.
- The redundant transfers, intermediate tensors, repeated work, or specialization opportunity to remove.
- What existing implementations already do, and the specific remaining difference.
- A plausible bound on end-to-end benefit and the cost of integration.
- A falsifiable prediction and an experiment that could reject it.

Inspect the existing backend before selecting FP8 KV dequantization as the contribution: the installed Triton attention implementation already contains FP8 dequantization logic, and the inspected baseline selected FlashAttention. Enabling FP8 KV is a settings change; an unused Triton implementation produces no inference benefit.

Reject a target whose plausible full-workload contribution is too small or whose purported optimization already exists in the measured path. Narrow the scope to one meaningful operation rather than building a new inference engine.

### Candidate screening and hypothesis

Screen a small set of narrowly scoped opportunities, then select one based on measured headroom and integration feasibility. Possibilities include avoiding intermediate materialization, reusing data across grouped-query heads, or specializing an operation for the observed decode shapes. These are candidates, not established opportunities in this model.

An example prediction is:

> Eliminating repeated memory reads should make the improvement grow with context length, while retaining a benefit at lower clocks.

Test the predicted relationship rather than only searching for a favorable configuration. Measure traffic where feasible, and distinguish direct measurements from analytical estimates. Reduced bytes do not guarantee reduced energy: occupancy, cache reuse, instruction count, and execution overhead can offset the benefit.

### Evaluation that isolates the cause

1. Establish kernel numerical correctness against the existing operation over representative and edge-case inputs.
2. Measure isolated latency and energy with sufficiently long repeated execution to resolve sensor and timing noise; document the measurement boundary.
3. Integrate into the real serving path and verify that it executes, including compatibility with the chosen graph/execution mode.
4. Compare A, B, and C on matched workloads, retaining the frozen judge and raw evidence.
5. Ablate individual implementation changes to identify which mechanism creates or removes the saving.
6. Evaluate multiple clock settings, batch sizes, and context lengths to determine where the result holds.
7. Confirm with repeated, interleaved baseline/candidate runs and report failures as well as wins.

Profile now rather than completing a broad settings grid first. Use a bounded settings search to establish B while developing and integrating the kernel. The existing baseline work remains useful infrastructure for this sequence.

### Separate discovery from evaluation

Choose implementation details and tuning parameters using a declared discovery set. Evaluate the selected implementation on held-out shapes, questions, and arrival patterns. Predefine how quality and latency are assessed on those evaluation workloads; do not change thresholds after observing their results.

Production-class GPU evaluation would strengthen external relevance, but is a separate experiment with its own qualified baseline. A laptop result does not imply the same gain on H100, H200, or B200 hardware.

### Possible contributions and their limits

| Finding | Potential contribution | Evidence required |
|---|---|---|
| The custom kernel reduces energy beyond tuned settings | An implementation improvement | Integrated measurements and an explained mechanism |
| The best kernel differs across clocks, batch sizes, or context lengths | A selection rule or dispatch policy | Reproducible crossover behavior and held-out validation; include selection overhead |
| Isolated kernel gains disappear in serving | An explained limit of the optimization | Ablations locating the integration overhead or small contribution |

The last outcome is harder to turn into strong research and should be a fallback, not the intended result. Finding no benefit without explaining why is insufficient. Similarly, demonstrating a positive saving on one chosen trace is weaker than showing a predictable mechanism that transfers to held-out conditions.

### What success would demonstrate

The engineering upside is the ability to connect profiling, Triton implementation, numerical validation, engine integration, and useful-work energy measurement. The research upside is a specific finding about when an implementation or kernel/clock combination is efficient and why. Commercial relevance requires that benefit to survive comparison with an already optimized production stack.

A small, repeatable incremental kernel saving with a causal explanation is more convincing for this capstone than attributing a large settings-only saving to the kernel. The next evidence needed is the profiling-backed proposal above, not another broad claim that inference tuning can save energy.

### Worklog discipline

For each experiment record: hypothesis, change, predicted effect, measured result, and interpretation. Preserve failed attempts and explain why a candidate was retained or rejected. This makes the final performance claim auditable and keeps exploratory decisions separate from held-out evaluation.
