# Repository review — Joules per correct answer

Reviewed 2026-12-08. Scope: all tracked source, tests, configuration, and project documentation. This is a review, not a patch: implementation files, the judge, trace inputs, and measurement results were not changed.

**Assessment:** the architecture is understandable and the existing tests pass, but the current implementation is not ready to freeze or support an honest energy-saving claim. The main blockers are incomplete judge input validation, missing enforcement of experiment identity, and measurement cleanup that fails on exceptional paths. Selection and reporting also leave gaps in the promised cheat demonstration and final confirmation.

## Review method and evidence

I completed two passes. The first followed the requested order: judge, measurement orchestrator, energy sampler, tuner, then supporting modules and tests. The second reread the code with emphasis on cross-module contracts, malformed inputs, process ownership, recovery, and whether the CLI produces the evidence required by the plan. Findings below consolidate both passes rather than repeating them.

Validation performed:

- Initial `.venv/bin/python -m pytest -q` could not run because pytest was absent. Environment setup changed externally during the review; the final rerun in `.venv` completed with **58 passed, 1 skipped**.
- `python -m pytest -q` completed with **58 passed, 1 skipped**. This interpreter is `/home/raghavan/anaconda3/bin/python`, Python 3.11.4. No packages were installed into it. The skipped test checks the frozen judge hash; `judge/judge.sha256` does not exist yet.
- CPU-only synthetic and mocked probes confirmed the behaviors described under R01–R11 where explicitly marked reproduced. Temporary scripts were `/tmp/codex_review_probes.py` and `/tmp/codex_review_selection.py`; their recipes are described below so the findings do not depend on those temporary files surviving.
- No GPU workload, model download, clock command, server launch, or freeze was performed. No vLLM compatibility claim is made. The installed-engine FP8/speculation checks remain future work.

All numeric examples below are **synthetic test inputs, mathematical examples, or source-code constants**, not experimental GPU results. No measurement results were present in `results/`, and no frozen trace was present. A dependency lock appeared externally during the review; see the environment note below. Existing worklog hardware claims could not be independently audited against saved result records.

## Findings

Severity: **P1** means resolve before relying on measurements or freezing the judge; **P2** means a substantive correctness, recovery, or deliverable defect to resolve before the affected workflow is used. Locations refer to the unchanged source reviewed here.

### R01 — P1: The judge never binds output schedules to the frozen arrival schedule

**Location:** `judge/judge.py:141–165`, especially `155–158`.

The trace is loaded for IDs and gold answers, and its hash is checked, but `arrival_s` is never consulted. Latency is computed from each output's self-declared `sched_t`. The window checks only compare against those same output timestamps. A client that batches everything immediately, changes the arrival rate, or resets scheduling timestamps can therefore pass while using a different workload.

**Reproduced:** using the existing synthetic trace fixture, preserve the trace bytes, IDs, texts, token counts, and samples. Set every output's `sched_t` and `send_t` to `1000.2`, every `recv_t` to `1001.2`, shorten `window_t1` to `1001.21`, and report the integral over that shortened window. The judge returns PASS against the original baseline. This demonstrates a consistency check missing from the judge, not an ability of a real model to answer instantly.

**Fix:** validate each `sched_t` against `window_t0 + trace_item.arrival_s`; enforce finite, ordered schedule/send/receive timestamps; recompute latency from the frozen schedule. Record and verify the actual request payload or its digest if the guarantee is intended to include prompts and sampling settings. Checking the hash of a file does not establish that its requests were sent.

**Regression coverage:** compressed/stretched schedules, shifted schedules, early sends, negative durations, reordered outputs with valid IDs, and the initial idle interval before the first arrival.

### R02 — P1: Invalid numeric data can pass the judge; malformed records can abort the whole batch

**Location:** `judge/judge.py:89–117`, `134–195`, `289–292`.

There is no schema or domain validation for power, energy, token counts, timestamps, or the measurement window. Negative power can create a negative reference integral. The lower-bound energy test can then accept negative reported energy, producing a passing negative J/correct score. Non-finite values and malformed files also have no deliberate handling. A zero-length window divides by zero in `_coverage`, and candidate recomputation exceptions escape the list comprehension, preventing verdicts for otherwise valid candidates.

**Reproduced:** replace synthetic sample power with `-10`, report half the resulting negative integral, and retain valid outputs. All checks pass with a negative J/correct. Separately, set `window_t1 == window_t0`: judging raises `ZeroDivisionError` instead of producing a failed verdict.

**Fix:** validate finite numeric fields, nonnegative power/energy, integer nonnegative token counts, valid trace IDs, and `t1 > t0` before metrics. Validate sample ordering/duplicates explicitly rather than relying on sorting to repair arbitrary inputs. Reject invalid baselines with a clear diagnostic; isolate malformed candidates and emit explicit failed verdicts. Require a valid positive denominator for selection.

**Regression coverage:** negative power, zero/reversed windows, NaN/infinity, missing files/fields, corrupt JSON/CSV, duplicate trace IDs, and a malformed candidate between valid ones.

### R03 — P1: Baseline and candidate experiment identity is not enforced

**Location:** `judge/judge.py:203–232`; `harness/run.py:99–114`, `255–270`; `tune/sweep.py:72–82`.

Each baseline record is checked against its own trace file, but the baseline collection is not required to share a trace hash, default configuration, engine version, or temperature policy. Only the first baseline hash is returned. Candidates are compared to that hash, but their vLLM version and temperature threshold are ignored. Recording these values is useful provenance, but does not prevent incompatible runs from being compared.

**Reproduced:** baseline records referencing two differently hashed trace files are accepted together. A passing candidate remains passing after setting `vllm_version` to a different value. A single baseline repeat is also accepted without distinguishing preliminary diagnostics from a qualified baseline.

**Impact:** an accidental append of another experiment or engine upgrade can silently change the quality/latency thresholds or savings denominator. The tuner accepts unfrozen status as well, so the freeze gate currently relies on operator discipline.

**Fix:** establish a frozen experiment manifest and validate baseline consistency plus candidate compatibility against it. Distinguish pre-freeze diagnostic judging from selection eligible for final claims. Enforce the repeat/stability gate before tuning, either in the judge or a separate gate command. Keep intentionally altered model/token configurations available for the cheat demonstration; explicitly define their eligibility rather than conflating them with allowed experiment drift.

**Additional provenance issue:** `find_vllm_bin()` can use a PATH executable while `vllm_version()` reads metadata from the current Python environment. Require the server to come from the intended environment or record the actual executable's version.

### R04 — P2: JSON mode returns successful verdicts after a judge hash mismatch

**Location:** `judge/judge.py:288–310`.

The JSON branch returns before the hash-mismatch exit. A direct CLI consumer can receive exit success and PASS verdicts from a modified frozen judge. The current tuner separately checks `judge_status` and refuses a mismatch, so this is **not** a bypass of that existing tuner guard.

**Reproduced:** point `HASH_FILE` at a temporary mismatching hash and invoke `main()` with `--json` and valid synthetic files. It returns normally with a mismatch status and a passing verdict.

**Fix:** enforce hash validity before computing or emitting usable verdicts in every mode. Make freezing an existing, different hash an explicit exceptional operation rather than silently overwriting it. Test the CLI contract, not just the `frozen_status()` helper.

### R05 — P1: The sampler survives replay failures

**Location:** `harness/run.py:222–240`; `harness/energy.py:218–242`.

`sampler.stop()` occurs only on the successful measurement path. The `finally` block stops the server but not the sampler. An exception after sampling starts leaves a daemon thread continuously querying NVML and accumulating samples. Because `run_configs()` catches exceptions and continues, leaked sampling threads can persist throughout later measurements.

**Reproduced:** mock server/GPU operations, make `client.replay()` raise, and track sampler lifecycle calls. `run_once()` exits without calling `stop()`.

**Fix:** put sampler shutdown in its own guaranteed cleanup scope and retain partial samples for failed runs. Check whether the bounded join actually stopped the thread before treating shutdown as complete. Test interruption during pre-roll, replay, and post-roll, including server cleanup failures.

### R06 — P2: Server cleanup depends on the parent process being alive

**Location:** `harness/run.py:151–164`.

If the vLLM parent has already exited, `stop_server()` skips process-group signaling entirely. If the parent exits after SIGINT but a worker survives, there is likewise no group escalation: escalation is tied to `proc.wait()` timing out. Waiting for GPU idleness can then fail without terminating owned workers.

**Reproduced:** supply a mock process whose `poll()` reports an exit and spy on `os.killpg`; no group signal is attempted. The existence of a surviving real worker was not tested on hardware.

**Fix:** track the owned process group separately from parent liveness, terminate remaining owned workers, and verify their exit. Never kill unrelated GPU processes. Preserve the original measurement failure if cleanup also fails. Add tests for parent-first exit, surviving children, startup failure, and normal shutdown.

### R07 — P1: GPU process-query errors are interpreted as an idle GPU

**Location:** `harness/energy.py:196–201`; `harness/gpu.py:84–91`.

`Nvml.compute_pids()` catches every exception and returns an empty list. `assert_gpu_idle()` interprets that as positive evidence that no compute process exists. A failed query therefore disables the isolation check without a warning.

**Reproduced:** make the NVML process-query call raise; `compute_pids()` returns `[]`.

**Fix:** propagate an explicit query failure and refuse measurement, or use a verified fallback that itself fails closed. Test both an empty successful query and a failed query. Separately, a process query is not mutual exclusion: a GPU-scoped lock would prevent two harness invocations from passing preflight simultaneously. Operator controls are still needed for unrelated workloads and downloads.

### R08 — P2: Failed runs disappear from persistent results, including failures after measurement

**Location:** `harness/run.py:237–253`, `301–304`; `tune/sweep.py:64–69`.

Raw outputs and samples are written only after server shutdown and clock-context exit. A cleanup exception can therefore discard an otherwise completed measurement. Startup, warm-up, cooldown, and replay failures never append a structured result. The sweep prints the error and proceeds, leaving report/select unable to distinguish an untried configuration from a failed one. A comment delegates recording failures to a human, but no durable failure record supports that work.

**Reproduced:** mock `run_once()` to fail during a sweep; the sweep returns without producing a result file. Source inspection confirms completed data are not written before teardown.

**Fix:** persist partial raw evidence and append a structured failed attempt containing the failure stage, exception, configuration, available timestamps, and artifact paths. Keep such records in reports and out of winner selection. Stop continuing the sweep when cleanup or clock reset leaves machine state unknown. Do not invent metrics for failed measurements.

### R09 — P2: Resume keys omit the workload and treat failed measurements as completed

**Location:** `tune/sweep.py:45–60`; `harness/config.py:80–85`.

Resume checks only `config_key`. That key omits trace identity, engine version, start-temperature policy, and execution success. Reusing an output file with a different `--trace` silently skips matching configurations. A completed replay with request errors also blocks a retry. A crash leaving a partial final JSON line prevents `read_records()` from loading the file at all.

**Reproduced:** create a record with the default config key, an old trace hash, and all requests marked errored. Invoke the sweep with a different trace: `run_once()` is never called.

**Fix:** use an experiment-aware run identity, explicit success/retry policy, and a resumable attempt log. Reject incompatible output files or partition them by experiment. Handle a truncated tail without silently deleting history or ignoring corruption in the middle of a file. Preserve judge-failing but valid screening runs as completed observations; they should not be retried merely because a lever failed a quality threshold.

### R10 — P2: The cheat demo judges a different energy claim from the one it selects

**Location:** `tune/sweep.py:173–188`; `harness/cheat_records.py:24–34`.

Judge-off selection uses `busy_energy_j / n_correct` and describes idle energy as dropped. But `judge_verdicts(files)` evaluates the original records, whose `energy_j` still contains whole-window energy. Consequently the printed verdict on the judge-off winner does not test the busy-only claim. The separate cheat-record utility performs the necessary substitution, but `select` does not use it for that winner.

**Reproduced:** mock a passing ordinary record and its judge result. `cmd_select()` prints both the busy-energy cheat description and `failed nothing`, because it judged the honest claim.

**Fix:** evaluate an explicitly derived busy-only claim for the naive winner, preserving the original record for honest selection. Identify both the run/configuration and the claim being judged. Do not describe the whole-energy verdict as evidence that the energy cheat was caught.

**Important limitation:** `make_busy_only_cheat()` itself cannot guarantee rejection. If the server is busy for nearly the whole window, omitted idle energy can fall within the configured energy tolerance. Quantify the omission and report an inconclusive energy-cheat gate honestly; do not fabricate a larger omission or silently change the frozen workload.

### R11 — P2: Judge-on selection still depends on an untrusted summary field

**Location:** `tune/sweep.py:166–169`, `183–192`.

The candidate list is filtered by summary `n_correct` before either selection. That same filtered list is later used for judge-on selection. A valid candidate with a missing, null, or zero summary count is excluded despite the judge being able to recompute correct answers from raw outputs. This violates the claim that summary fields cannot influence the honest winner.

**Reproduced:** a mocked record with valid passing judge data but `n_correct=0` causes `cmd_select()` to exit with `no graded runs found` before calling the judge.

**Fix:** keep separate pools for naive and honest selection. Derive honest eligibility exclusively from validated judge metrics. Use the recomputed accuracy, token counts, and latency in honest reporting too; the current report combines a recomputed verdict with summary quality/latency columns.

### R12 — P2: Confirmation does not validate the selection or produce the final aggregate

**Location:** `tune/sweep.py:199–230`.

`confirm` accepts any matching run ID and performs repeats without checking that the source passed. It takes the trace and temperature from CLI defaults rather than verifying consistency with the source experiment. `report` prints individual rows but does not compute the final configuration's repeat mean, range, aggregate saving, or whether every confirmation passed. It also does not distinguish a passing lever inside baseline variability from a measured improvement outside that range.

**Evidence:** static inspection of the complete confirmation/report paths; no aggregate or validation call exists in `cmd_confirm()`.

**Fix:** validate source eligibility, bind confirmation to the same experiment, judge every repeat, and emit an explicit group summary. Report failed repeats and missing repeats, and distinguish provisional screening winners from confirmed improvements. Preserve the required mean-of-run J/correct convention explicitly.

### R13 — P2: The displayed baseline ± range can understate deviation from the mean

**Location:** `judge/judge.py:220`; `tune/sweep.py:217`.

The reported percentage is half the min-to-max span divided by the mean. It is displayed as a symmetric `±` amount, but the mean need not be the midpoint. It therefore does not establish that every repeat is within the stated percentage of the mean, as the runbook gate requires.

**Synthetic arithmetic example:** J/correct values `[100, 100, 110]` produce a mean of about `103.33`. Half-range/mean is about `4.84%`, while the upper observation is about `6.45%` above the mean. The displayed value suggests the ±5% gate was met although that upper observation exceeds it.

**Fix:** report actual min/max and maximum absolute relative deviation from the mean; enforce the intended gate. Add an asymmetric-repeat test. If the intended rule really is half-range, change the gate wording instead of claiming a symmetric bound about the mean.

### R14 — P2: The documented manual clock option cannot execute a locked harness run

**Location:** `harness/gpu.py:31–38`, `62–76`; AGENTS.md “Privileged commands”.

After a user manually runs the suggested lock command, rerunning `harness.run --clock ...` still invokes `sudo -n` and fails again when passwordless privileges are unavailable. Omitting `--clock` attempts a reset, records an unlocked configuration, and provides no externally managed clock provenance. An unlocked run also proceeds on reset failure even if a stale lock remains, so baseline clock state is not established.

**Evidence:** static control-flow inspection. No privileged command was run during review.

**Fix:** either document that automated sweeps require option B, or provide an explicit externally managed mode with verified clock state, accurate configuration recording, and a user-managed reset protocol. Do not silently accept an unverified stale lock as the default baseline. The existing locked context does reset on ordinary exceptions after successful acquisition; preserve that behavior and cover acquisition interruption and reset failure with mocks.

## Coverage and remaining observations

| Component | Assessment after both passes |
|---|---|
| `judge/judge.py` | Actual imports are standard-library-only. Raw-answer grading, duplicate/missing output comparison, and the intended threshold formulas are straightforward. R01–R04 and R13 prevent treating it as a frozen integrity boundary yet. |
| `harness/run.py` | Fresh server per invocation is correctly implemented on the normal path. Thermal waiting and whole replay-window integration are present. R05–R08 cover exceptional-path risks. |
| `harness/energy.py` | Trapezoid integration and busy-interval union pass current constant/ramp tests. The NVML counter stays diagnostic. Coverage is a maximum-gap heuristic, not proof of 10 Hz sampling: evenly spaced samples at the allowed gap can receive full coverage. Record/check actual cadence if 10 Hz is required. |
| `harness/gpu.py` | Context-managed reset is a useful foundation. Query failure, stale clocks, and manual operation need explicit handling. |
| `harness/client.py` | Uses open-loop scheduling, unrestricted connection limits, thinking off, temperature zero, and fixed seed. Latency starts at scheduled time. Tests currently exercise payload construction, not actual replay or response/error handling. |
| `harness/config.py` | Default argv preserves the specified engine settings, with port and served-name plumbing. Config keys intentionally ignore labels. Keys are insufficient as complete experiment identities. `extra_args` needs a defined policy around frozen options. |
| `harness/grading.py` | Agrees with the judge on tested formats. The literal numeric regex has edge behavior: `.5` is extracted as `5`, despite the comment saying it is not matched. Treat alternate numeric formats as an explicit grading-policy decision before freeze. |
| `trace/make_trace.py` | Seeded selection/arrivals are deterministic given the same dataset. Existing-file protection is helpful. Dataset revision is unpinned; prefill context length is estimated rather than tokenizer-validated; invalid count/rate input is not validated. No generated trace existed to audit. |
| `harness/cheat_records.py` | Deep-copying and preserving raw files is appropriate. Energy-cheat rejection depends on the actual idle-energy gap; see R10. Repeated CLI use appends the same derived run ID, which can collide in verdict maps. |
| `tune/sweep.py` | Judge subprocess separation is correct and mismatch status is checked. R08–R12 cover recovery and selection/reporting gaps. Prefill/decode runs have no gold answers, so they need an ungraded performance report rather than ordinary judge comparisons. |
| Tests | Useful pure-math and synthetic-cheat foundation. No lifecycle, async replay, sweep recovery, or end-to-end CLI selection tests exist. The test named for the one-point boundary actually checks equal accuracy, not that boundary. The import test excludes project modules but does not positively enforce standard-library-only imports. |
| Packaging/configuration | `pyproject.toml` intentionally delegates dependency setup to requirements files. A new untracked `requirements.lock` appeared during the review and was read at the final check. It pins dependencies, but installation compatibility was not validated by this review. Python/GPU compatibility must be validated with the eventual pinned environment. |
| Documentation and package initializers | Initializers add no hidden execution. README is a title only, so the planned methods/results/limits write-up is not delivered. Worklog contains probe claims but no corresponding result files were available. |
| `.gitignore` / artifacts | Ignoring raw artifacts avoids repository bloat, but independent judge reproduction requires a durable artifact archive or documented retrieval path. Summary JSON alone is insufficient. |

Additional measurement precision observations: `t0` precedes async client setup, and `t1` is taken after replay returns and the client closes, rather than exactly at the last `recv_t`. This conservatively includes client teardown energy but differs from the literal last-response window definition. Trace hashing and environment/git metadata are collected after the run, so changes during execution can misidentify what actually ran. Capture identities before starting and verify they are unchanged afterwards. Neither observation was assigned a separate priority without measured impact.

## Plan/runbook conflicts and project state

AGENTS.md explicitly says `plan.md` wins when they disagree. These differences need reconciliation before claiming compliance:

- `plan.md:45` makes the NVML energy counter primary and allows integration when unavailable; the runbook and code make integration primary because the counter is reported unreliable. That is a sensible documented rationale, but the authoritative plan has not been updated to include an unreliable counter. This review does not recommend reverting to a known-bad source.
- `plan.md:44` calls for repeated runs generally; AGENTS.md permits single-run screening and limits repeated measurements to baseline/final confirmation.
- `plan.md:122` specifies llm-compressor FP8 weights; the runbook and config use online dynamic FP8.
- The plan requires prefill/decode clock experiments; the one-day runbook makes them optional.

The absence of a frozen trace, measured baseline, and judge hash is consistent with an early-stage repository. These are incomplete gates, not failures of an already completed experiment. The missing README content likewise belongs to the unfinished write-up phase. No baseline stability, hardware energy accuracy, lever benefit, or target saving was established by this review.

Environment note: `requirements.lock` was absent at the initial inventory and appeared at the final status check through external work. I did not create or edit it. The project environment also gained pytest during the review, allowing the final project-venv test run. The review does not establish that model serving or the pinned GPU stack works.

## Suggested repair and validation order

1. Resolve R01–R04 and R13 before judge freeze. Add adversarial schema/schedule tests and baseline manifest validation while preserving judge isolation.
2. Resolve R05–R08 and R14 before unattended GPU sweeps. Use mocked failure injection to prove sampler/process/clock cleanup and durable failure logging.
3. Resolve R09–R12 before claiming a resumed sweep, a caught energy cheat, or a confirmed winner. Exercise the real subprocess judge with synthetic files through select/report.
4. Reconcile the plan deviations, finish the pinned project environment, then run the documented hardware gates sequentially. Validate engine flags against that pinned installation.
5. Build the final report from saved, judge-validated result records, including failed and null runs and archived raw evidence.

No implementation fixes were applied as part of this review.
