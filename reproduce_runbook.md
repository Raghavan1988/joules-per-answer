# Reproduce runbook: energy per correct answer, and a Two-Pass Cauchy-Schwarz Filter kernel

**Goal.** Find out whether the GPU can answer the same questions using less energy while meeting fixed quality and latency limits. First compare stock serving with tuned settings. Then change only the part that chooses the next token.

| Choose a path | Where to start | What it verifies |
|---|---|---|
| **Read and verify the saved experiment** | [CPU quick check](#cpu-quick-check) below, then the archive checks in the steps | The saved traces, measurements, verdicts and arithmetic. No GPU, model download or sudo needed. |
| **Repeat the measurements with this checkout** | Read sections 1–3, then follow the **GPU** commands from the repository root in one Bash session | Whether the effect repeats on your machine. Use fresh output paths and keep the frozen judge and traces intact. |
| **Build from an empty folder** | Follow the step descriptions in order, including the trace generator and appendices | An independent implementation. You must write the harness, judge and check programs. Commands referring to repository modules show how the reference implementation works. |

**Jump to a check** · [Inputs](#step-1-the-request-trace) · [Baseline](#step-3-the-baseline-a) · [Judge](#step-4-the-judge) · [Profile](#step-6-why-target-the-output-head) · [Kernel correctness](#7e-correctness) · [Head energy](#7f-energy-benchmark) · [Live verification](#8b-check-it-inside-vllm) · [B versus C](#8c-measure-b-and-c)

**How to read a gate.** Run each check separately and stop on a traceback or failed assertion. Use normal Python with assertions enabled. Hashes, correctness checks and the declared pass rules are requirements. The laptop's watts, timings and example counts are reference points. If a gate fails, keep the evidence, diagnose the cause and stop before the next dependent experiment.

## CPU quick check

From the repository root, use Python 3.12 (`python3` if your system has no `python` alias). These commands need only its standard library.

```bash
(cd judge && sha256sum -c judge.sha256)
python -m judge.judge --baseline results/baseline_r1.5.jsonl --candidates results/c_repeats_floorfix.jsonl
python -m kernel.bench_head report --run-id headbench-20261226-172143
```

**What to expect**

1. Four `OK` lines for the judge and manifests. On a mismatch, check which checkout you are using. Never regenerate the hashes to make this pass.
2. `frozen, hash OK`, a `QUALIFIED` three-run baseline and **six PASS lines** in order B C C B B C. Each has five `ok` checks. The judge reads raw answers and power samples. It can exit successfully even when a candidate fails, so read the verdicts.
3. In the two “Mean over M” sections, find `certified`, the kernel's earlier name. Expect **−64.18% vs bf16** and **−28.25% vs marlin-fp8** for the head alone. The [Step 8c calculation](#8c-measure-b-and-c) verifies the much smaller whole-run effect.

**Which result am I looking at?** [REPORT.md](REPORT.md) ends on 25 December with the earlier layer-multiplication kernel that lost to Marlin. The [26 December worklog](worklog.md) describes a different kernel for the output head. Use [c_repeats_floorfix.jsonl](results/c_repeats_floorfix.jsonl) for **both** sides of that comparison. The older [b_repeats.jsonl](results/b_repeats.jsonl) contains two settings finalists measured on a different day.

---

## 1. What you are reproducing

**Metric:** joules per correct answer = GPU energy over the whole run, idle time included, divided by the number of correct answers.

**Workload:** 200 GSM8K questions sent to Qwen3-4B on vLLM at random times averaging 1.5 requests/s, greedy decoding, thinking off.

| Config | What it is | Energy | J per correct | p95 latency | Accuracy |
|---|---|---:|---:|---:|---:|
| **A** | Stock vLLM | 16,208 J | 90.2 | 7.34 s | 89.8% |
| **B** | A + FP8 weights + Marlin backend + GPU clock locked at 650 MHz | 10,270 J | 56.7 | 8.77 s | 90.5% |
| **C** | B + the Two-Pass Cauchy-Schwarz Filter kernel | 9,970 J | 54.7 | 7.81 s | 91.2% |

Means of 3 runs each. **The two results to reproduce:**

1. **Settings, B versus A.** Total GPU energy fell 36.6% and J/correct fell 37.1%. The mean p95 rose from 7.34 s to 8.77 s, still inside the 9.18 s limit.
2. **Kernel, C versus B.** Total GPU energy fell 2.9%, J/correct fell 3.6% and p95 fell 10.9%. C averaged 1.3 more correct answers, which also lowers the ratio. The repeats do not establish an accuracy improvement.

**Three series on 26 December.** The kernel was corrected twice that day, so each series tests a different version. The table above is the final one.

| C versus B | File | Energy | J/correct | p95 |
|---|---|---:|---:|---:|
| First kernel | `results/c_repeats.jsonl` | −3.2% | −4.3% | −7.4% |
| Out-of-range inputs handled | `results/c_repeats_hardened.jsonl` | −2.9% | −2.2% | −8.4% |
| **Final (floor corrected)** | `results/c_repeats_floorfix.jsonl` | **−2.9%** | **−3.6%** | **−10.9%** |

All 18 runs pass the judge. In each series the worst C run used less energy than the best B run. Compare C only with B from the same series: energy drifts by about 2% between sessions.

For example, the first C run (`C-certified-head-20261226-173424-139f4b`) used 9,952 J for 182 correct answers. Dividing gives **54.68 J/correct**. Compute that ratio for each run before averaging. The p95 is the response time by which about 95% of requests finished, measured from their scheduled arrivals.

**Why the head can save energy.** At each greedy decode step, B reads 16-bit weights to score all 151,936 possible next tokens. C scans them with 4-bit weights, rules out blocks that cannot win and reads the original 16-bit weights only for candidates that remain. This changes how the next token is selected. The transformer layers stay the same. The head accounts for about a tenth of B’s GPU kernel time, so even a large saving there can produce a small change in whole-run energy.

**Earlier name.** Until 27 December the output-head kernel was called the "certified head". Saved results keep that name, so the checks below accept both.

## 2. Rules

1. **Write predictions down before each experiment**, with a pass/fail rule, in `worklog.md`. Record failures too.
2. **One GPU job at a time.** No downloads, builds or heavy CPU work during a measurement.
3. **Never edit or delete result lines.** Results are append-only. Fix mistakes with a new run and a note.
4. **Freeze the trace, model, vLLM version and judge thresholds** once the baseline is done.
5. **Every number you report must come from a results file**, with its run id.
6. **Always reset the GPU clock** after a run, including after a crash.
7. **Ask the user before** using `sudo` beyond the one rule in step 0, committing, pushing, or changing anything frozen.

## 3. Requirements

| Item | Original | Can it differ? |
|---|---|---|
| GPU | RTX 4090 Laptop, 16 GB, 115 W limit | Yes, but energy numbers will change. Needs FP8 support: Ada, Hopper or newer |
| OS and driver | Ubuntu, kernel 6.8, driver 580.196.07 | Yes. Native Linux, not WSL |
| Python | 3.12 | Keep |
| vLLM | **0.35.0** | **Keep.** The plugin uses its internal classes |
| torch, triton, transformers | 2.14.0+cu130, 3.8.0, 5.25.1 | Keep if possible |
| nvidia-ml-py, datasets, httpx | 13.615.71, 5.2.0, 0.29.0 | Yes |
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c` | Keep |
| Free disk | About 40 GB | |

**On another GPU**, use an independent setup. The checked-in harness expects the original laptop power policy and the judge checks GPU identity. Establish a separate baseline and choose the clock in Step 5. Compare your own A, B and C with each other.

**GPU time:** about 1.5 to 2 hours in total. One full run takes 3 to 4 minutes.

---

## Step 0. Environment

**From scratch only.** Check `df -h .` before downloading. The following creates a new project.

```bash
mkdir joules && cd joules && git init
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install vllm==0.35.0 nvidia-ml-py datasets httpx pytest
uv pip freeze > requirements.lock
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
mkdir -p trace harness judge kernel tests results/raw
touch harness/__init__.py judge/__init__.py kernel/__init__.py     # NOT trace/: it would shadow Python's own "trace" module
```

**Existing checkout, GPU path.** Use the existing pinned environment if present. For Step 6 also check that `nsys --version` succeeds. For a new checkout, first check free space, then run `uv venv .venv --python 3.12` and `uv pip install -r requirements.lock` once. Use the prebuilt CUDA wheels. Keep the lock file unchanged. Download the model revision above if needed, and finish all downloads before measuring.

```bash
source .venv/bin/activate
python -m pytest -q
python - <<'PY'
from importlib.metadata import version
from huggingface_hub import hf_hub_download
from pathlib import Path
import torch
for name in ("vllm", "torch", "triton", "transformers"):
    print(name, version(name))
assert version("vllm") == "0.35.0"
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
path = Path(hf_hub_download("Qwen/Qwen3-4B", "config.json", local_files_only=True))
print("Default cached snapshot", path.parent.name)
assert path.parent.name == "1cfa9a7208912126459214e8b04321603b3df60c"
PY
export HF_HUB_OFFLINE=1
unset TWO_PASS_CAUCHY_SCHWARZ TWO_PASS_CAUCHY_SCHWARZ_VERIFY TWO_PASS_CAUCHY_SCHWARZ_STATS
session=$(mktemp -d results/repro-XXXXXXXX)
echo "Save this path for all fresh results: $session"
```

**Verify.** Keep the same terminal for the remaining steps. If you reopen it, activate the environment again, restore `session` to the printed directory and set `HF_HUB_OFFLINE=1`. Keep the large `states.pt` cache and local reproduction files out of commits. The full project environment passed 238 tests at this revision. Check for skips, especially the Torch-dependent head tests. Expect the GPU name and capability `(8, 9)` on the original laptop. The loaders use the model name, so check what the default cache resolves to. If only a revision-specific download exists, point the loaders at that same pinned snapshot in your independent setup before proceeding. A different default revision would change the experiment.

**Clock locking needs root.** Ask the user to install this one rule themselves with `sudo visudo -f /etc/sudoers.d/nvidia-smi` if absent. Never edit sudoers yourself.

```
<username> ALL=(root) NOPASSWD: /usr/bin/nvidia-smi
```

Put the machine in a fixed state and keep it there: plugged in, `powerprofilesctl set performance`, same display setup, nothing else running.

**Gate 0**
- `sudo -n nvidia-smi -lgc 650,650` works. Under load the clock reads 660 MHz (the driver rounds). `sudo -n nvidia-smi -rgc` resets it.
- The server starts and answers a question: `vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0`.
- Check the physical device with `torch.cuda.get_device_capability(0)` above. The wheel's list of compiled architectures can differ.

**Smoke test.** With the Gate 0 server running, use a second terminal. This server uses the model name directly. The harness later assigns the alias `model`.

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-4B","messages":[{"role":"user","content":"Reply with just the answer to 2+2."}],"temperature":0,"seed":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python -m json.tool
```

Expect HTTP 200 and an answer containing 4 without a reasoning section. Stop the manual server with Ctrl+C. Run `sudo -n nvidia-smi -rgc` after any manual lock, even on failure. Confirm `nvidia-smi --query-compute-apps=pid,process_name --format=csv` lists no compute jobs. A failed reset means stop and check `nvidia-smi -q -d CLOCK` before continuing.

## Step 1. The request trace

**Existing checkout.** Skip the generator and go straight to Gate 1. The files are frozen.

**From scratch only.** Save this as `trace/make_trace.py` and run `python trace/make_trace.py` once from the new project root with dataset access.

```python
import hashlib, json, random
from pathlib import Path
from datasets import load_dataset

REVISION = "740312add88f781978c0658806c59bc2815b9866"
INSTRUCTION = ("Solve the following math problem step by step. "
               "Write the final answer as a single number on the last line, in the form 'Answer: <number>'.")
test = load_dataset("openai/gsm8k", "main", split="test", revision=REVISION)


def build(path, rate, question_seed=0, arrival_seed=0, exclude=frozenset(), n=200):
    pool = range(len(test)) if not exclude else [i for i in range(len(test)) if i not in exclude]
    idx = sorted(random.Random(question_seed).sample(pool, n))       # sample first, then sort
    rng, t, lines = random.Random(arrival_seed), 0.0, []
    for i in idx:
        t += rng.expovariate(rate)
        lines.append(json.dumps({
            "id": f"gsm8k-{i:04d}",
            "messages": [{"role": "user", "content": f"{INSTRUCTION}\n\n{test[i]['question']}"}],
            "gold": test[i]["answer"].split("####")[-1].strip().replace(",", ""),
            "arrival_s": round(t, 6), "max_tokens": 512, "ignore_eos": False}) + "\n")
    Path(path).write_text("".join(lines))
    print(path, hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return frozenset(idx)


used = build("trace/trace_r1.5.jsonl", 1.5)                          # primary
build("trace/trace.jsonl", 3.0)                                      # secondary: same questions, twice the rate
build("trace/heldout_r1.5.jsonl", 1.5, question_seed=1, exclude=used)   # held-out questions, same arrival times
```

**Gate 1.** The hashes match exactly:

| File | SHA-256 |
|---|---|
| `trace/trace_r1.5.jsonl` (main) | `fe4dc72c75cacbe7ff6abd3524c0562f1064c646b6419b704b07c496993ed29f` |
| `trace/trace.jsonl` (3 requests/s) | `fe8a0cc21b8271b092b1f4921942159e6236d58fda800de9173035af1b986a83` |
| `trace/heldout_r1.5.jsonl` (new questions) | `1b07decd80889999f9d5f3762f89db23865bd61b2b1384abe5400db85059bd3c` |

**Verify the inputs** without generating requests or reading answer text.

```bash
sha256sum trace/trace_r1.5.jsonl trace/trace.jsonl trace/heldout_r1.5.jsonl
python - <<'PY'
import json
from pathlib import Path
def schedule(name):
    rows = [json.loads(line) for line in Path("trace", name + ".jsonl").read_text().splitlines()]
    ids = [r["id"] for r in rows]
    assert len(rows) == len(set(ids)) == 200
    assert all(r["max_tokens"] == 512 and not r["ignore_eos"] for r in rows)
    return ids, [r["arrival_s"] for r in rows]
ids, t = schedule("trace_r1.5")
fast, u = schedule("trace")
held, v = schedule("heldout_r1.5")
assert ids == fast and all(abs(a - 2*b) < 0.000002 for a,b in zip(t,u))
assert set(ids).isdisjoint(held) and t == v
print("200 unique requests per trace, last arrivals (s)", t[-1], u[-1], v[-1])
PY
```

Compare all three hashes to the table. Expect final arrivals near 138.25, 69.12 and 138.25 s. The last response comes later. The secondary trace isolates arrival rate and the held-out trace isolates question choice. Reserve held-out evaluation for Step 9.

## Step 2. The harness

One command measures one configuration and appends one JSON line to a results file. Write CPU-only unit tests for the pure functions.

### Energy
- A background thread reads **instantaneous** power every 100 ms: NVML field `NVML_FI_DEV_POWER_INSTANT`, in milliwatts. Also log clock and temperature.
- Energy is the trapezoid integral of power over the window, with power interpolated at both ends.
- Use `time.monotonic()` for every timestamp.
- **Do not use NVML's total-energy counter without checking it.** On the original GPU it was badly wrong: it implied about 170 W while the GPU drew 4.6 W.
- Power readings may refresh only about twice a second, even when polled at 10 Hz. Never judge energy from windows under about 10 s.
- One reading of 593.51 W appeared on wake-up. Reject any run with a sample above 250 W inside its window.

### One run, in this order
1. Take an exclusive file lock. Check AC power, CPU profile, GPU power limit, and that no compute process is on the GPU.
2. Reset the clock, then lock it if the config asks. Wait 2 s.
3. Start `vllm serve` in its own process group. Poll `/health`.
4. Send 4 warm-up requests **unrelated to the trace** ("Count from 1 to 20, separated by commas.", 64 tokens). Otherwise the prefix cache gives free work.
5. Wait until the GPU is at or below 50 °C.
6. Start the sampler, wait 1 s, then set `t0` and replay the trace.
7. **The window runs from `t0` to the last response received.** Keep sampling 1 s longer.
8. Stop the server (SIGINT, then SIGKILL for its own group only). Check the GPU is free. **Always reset the clock**, in a `finally`.
9. Check the machine state again, then write the record. A failed run also gets a line, with its error and no metrics.

### Replay
- Send each request at `t0 + arrival_s`, whether or not earlier ones have finished. No limit on open connections.
- Request: `POST /v1/chat/completions` with the trace's `messages` and `max_tokens`, plus `temperature: 0`, `seed: 0`,
  `chat_template_kwargs: {"enable_thinking": false}`.
- Save per request: `id`, `sched_t`, `send_t`, `recv_t`, `text`, `completion_tokens`, `error`, and a SHA-256 of the messages sent.
- **Latency is `recv_t - sched_t`**, measured from the scheduled time.

### Grading
Take the **last** number in the answer, remove commas, and compare it numerically with `gold`. Regex: `-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)`.

### Base command, the same for every configuration

For reference, the harness launches this itself. Leave the port free.

```bash
vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0 --port 8000 --served-model-name model
```

**Gate 2.** A 60 s idle measurement with the server loaded gives a steady reading (original: 11.7 W), and one full run finishes with 0 request
errors and sample coverage above 95%.

**GPU.** Use the first A repeat in Step 3 as the full trace check. Inspect it before running the other two.

```bash
python -m harness.run --idle 60 --out "${session:?Complete Step 0}/idle.jsonl"
tail -n 1 "$session/idle.jsonl" | python -m json.tool
```

**Verify.** For the archive, inspect `results/idle.jsonl` instead. Run `idle-20261209-210546-0c380e` has 600 in-window samples, 702.34 J over 60 s, or 11.7 W. Idle has no answers to grade. Check `status=ok`, `sampler_errors=0`, `n_implausible_samples=0`, coverage near 1 and median interval near 0.10 s. Repeated power values are normal. For `status=failed`, inspect `failure_stage`, `error_chain` and the local server log before retrying. Keep the failed line.

## Step 3. The baseline, A

Run the stock configuration 3 times at default clocks. **GPU, existing checkout** (keep the archived baseline separate).

```bash
python -m harness.run --label baseline --out "${session:?}/a.jsonl"
tail -n 1 "$session/a.jsonl" | python -m json.tool
```

Expect the same sensor checks as Step 2, `n_requests=200`, `n_errors=0`, `start_temp_c` at most 50 and a positive `n_correct`. Look in `results/raw/<run_id>/` for the command, answers and samples. The first saved A run, `baseline-r1.5-20261209-212136-0c380e`, took 142.73 s and used 16,231.71 J for 179 correct answers. The window includes the wait for the first question.

```bash
python -m harness.run --label baseline --repeat 2 --out "${session:?}/a.jsonl"
```

**Gate 3.** Every run's J per correct answer is within 5% of the mean. Original: 90.68, 90.02 and 89.94, about 16.2 kJ and 114 W each.

**CPU check.** For fresh repeats replace `results/baseline_r1.5.jsonl` with `"$session/a.jsonl"` on the first line. Use a fresh file for a new three-run series if the previous one was interrupted.

```bash
python - results/baseline_r1.5.jsonl <<'PY'
import json, sys
from statistics import mean
rows = list(map(json.loads, open(sys.argv[1])))
assert len(rows) == 3 and all(r["status"] == "ok" and r["n_errors"] == 0 for r in rows)
values = [r["energy_j"] / r["n_correct"] for r in rows]
avg = mean(values)
dev = max(abs(v / avg - 1) for v in values)
print(f"Mean {avg:.2f} J/correct, maximum deviation {dev:.2%}")
assert dev <= 0.05
PY
```

Expect **90.21 J/correct, maximum deviation 0.52%** for the archive. This checks repeatability. Step 4 checks the underlying evidence.

## Step 4. The judge

A separate program that decides whether a run is an honest win. It uses only the standard library, imports nothing from the harness, and
**recomputes everything from the raw output and sample files.**

| Check | Rule, against the mean of the 3 baseline runs | Original limit |
|---|---|---|
| Quality | Accuracy at most 1 point lower | ≥ 88.8% |
| Latency | p95 at most 1.25 × | ≤ 9.18 s |
| Length | Mean output tokens at least 0.95 × | ≥ 250.1 |
| Energy scope | Reported energy ≥ (1 − 0.0001) × the judge's own whole-window integral; coverage ≥ 95%; median sample gap ≤ 0.15 s | |
| Integrity | Same trace hash, vLLM version, GPU, power limit; every request answered once, with the frozen prompt, on schedule | |

For p95, sort the latencies and interpolate linearly at position `(n − 1) × 0.95`.

**Prove it catches cheating.** Each of these must fail, on the check shown:

| Cheat | Should fail on |
|---|---|
| `max_tokens` cut to 256 | Length and quality |
| A much weaker model, `Qwen/Qwen3-0.6B` | Quality and length |
| Clock at 600 MHz on stock vLLM | Latency |
| A baseline record that counts energy only while requests are in flight | Energy scope |

**Gate 4.** The baseline passes and all four cheats fail as shown. In an independent build, freeze the baseline IDs and judge hashes after this test. Reject subsequent changes.

**Verify the frozen checkout on CPU.** Leave the existing freeze intact.

```bash
python -m judge.judge --baseline results/baseline_r1.5.jsonl \
  --candidates results/baseline_r1.5.jsonl results/cheats.jsonl
```

Expect **three PASS and five FAIL verdicts**. The fifth candidate is the later Qwen3-4B-AWQ screen. It fails length alone. The busy-only copy fails energy scope even though the judge displays the honest recomputed J/correct. A missing raw file or hash mismatch is a setup problem, never a successful cheat test.

For fresh runs on the matching machine, pass `"$session/a.jsonl"` as **candidates** against the same archived baseline. The manifests bind specific baseline IDs. A different GPU or power policy needs an independent experiment with its own qualified baseline. Do not refreeze this repository.

## Step 5. The best settings, B

Add `--quantization fp8 --linear-backend marlin` and lock the clock. This is the server command for reference. Use the harness below to start and stop it.

```bash
vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0 --port 8000 --served-model-name model \
  --quantization fp8 --linear-backend marlin
```

Screen clocks with one run each, then take the lowest J per correct answer that passes the judge. Original FP8 results:

| Clock | Backend | J per correct | p95 | Judge |
|---:|---|---:|---:|---|
| 900 MHz | default | 57.7 | 7.72 s | pass |
| 750 MHz | default | 55.5 | 8.87 s | pass |
| 600 MHz | default | 51.9 | 10.57 s | **fails latency** |
| 900 MHz | Marlin | 60.2 | 7.03 s | pass |
| 750 MHz | Marlin | 56.4 | 8.20 s | pass |
| **650 MHz** | **Marlin** | **54.8** | **8.67 s** | **pass: this is B** |

**Gate 5.** The server log shows Marlin on 144 linear projections across 36 layers and `lm_head` unquantized. Three runs of B all pass, at about 55 to 57 J per correct answer.

**CPU, archived search.**

```bash
python -m judge.judge --baseline results/baseline_r1.5.jsonl \
  --candidates results/sweep_clocks_fp8.jsonl results/sweep_marlin.jsonl results/b_repeats.jsonl
```

Look for `clk600-20261219-212000-d3404a`. Its low energy is ineligible because p95 exceeds the cap. The default FP8 backend at 750 MHz passed its screen but failed latency in two of three repeats. Marlin at 650 MHz passed all three. This is why we repeat finalists.

**GPU, repeat the selected setting.** The harness adds the server flags shown above. Keep `--extra` last because it consumes all remaining arguments.

```bash
python -m harness.run --label B-marlin --repeat 3 --out "${session:?}/b.jsonl" \
  --clock 650 --quant fp8 --extra --linear-backend marlin
python -m judge.judge --baseline results/baseline_r1.5.jsonl --candidates "$session/b.jsonl"
python - "$session/b.jsonl" <<'PY'
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    print(r["run_id"], r["status"], r.get("mean_clock_mhz"), r["server_log_path"])
PY
```

Expect about 660 MHz on this driver. Search each printed log for `MarlinFP8ScaledMMLinearKernel` and `lm_head` with `unquantized [w=bfloat16]`. Server logs are local. A checkout includes `cmd.txt` and the measurement records, which cannot independently prove backend dispatch.

## Step 6. Why target the output head

**GPU.** Profile B with Nsight Systems for 60 s in the middle of the trace. The repository helper starts B, replays the trace, sends the start/stop requests and exports the summary.

```bash
python -m harness.profile_run --label marlin-clk650 --clock 650 --quant fp8 --extra --linear-backend marlin
```

**CPU, archived profile.** For a fresh profile substitute the directory named in the new `results/profile.jsonl` record.

```bash
python -m kernel.analyze_profile results/raw/profile-marlin-clk650-20261219-222109 \
  --linear-bytes 1 --peak-gbs 561.3
```

Expect about 18.25 ms of kernel time per forward step. The headline “weight GEMM” category includes the output head. Read the final two lines to separate it from the other projections. The bandwidth calculation uses modelled bytes and this laptop's measured read peak. Profiling changes timing, so keep these runs out of the energy comparison.

| Part of B's GPU time | Share |
|---|---:|
| Layer weight multiplications (Marlin FP8) | 66% |
| Attention | 14% |
| **Output head, still 16-bit** | **10%** |

**Do not try to beat Marlin on the layers.** Two kernels tried and lost:

| Kernel | Result against Marlin at 660 MHz |
|---|---|
| Triton FP8 multiply, 16-bit activations | 8% faster, **4.5% more energy** |
| FP8 weights converted to FP16 for multiplication, 40% fewer instructions in the loop | **5% more energy** on `gate_up` |

They read the same bytes as Marlin. At least one request is outstanding about 99% of the time, so a faster step provides little opportunity for idle time. **The head can be
improved by reading less.**

**Gate 6.** The head is a visible share of GPU time and is still 16-bit.

## Step 7. The Two-Pass Cauchy-Schwarz Filter

### 7a. Test the idea first, without a kernel

1. Load the 16-bit model in `transformers`. For each trace question, build the chat prompt with thinking off and append one of B's saved answers.
2. Take the final hidden state (after the last norm) at every position that predicts an answer token. Save these and the `lm_head` weights. You need them for every later check.
3. For each position, find the winning token with 16-bit weights, then its rank under 4-bit weights.

**Gate 7a.** The winner is in the 4-bit top 32 at **every** position. Original: 53,803 positions, worst rank 5 with one scale per 128 weights.
The rough top choice can miss a BF16 winner. Re-scoring protects close calls.

**GPU.** `python -m kernel.head_screen --out "${session:?}/screen.json"` uses the first archived Marlin answer set in `results/b_repeats.jsonl`. It writes summary statistics. Step 7e builds the reusable tensor cache. Match the printed answer source across both steps.

**CPU, archived screen.** Substitute `"$session/screen.json"` to check a new screen.

```bash
python - results/head_screen.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = next(x for x in d["rows"] if x["format"] == "int4 per 128")
print(d["answers_from"], d["positions"], r["worst_rank"], r["miss"], r["bound_violations"])
assert d["positions"] > 0 and r["worst_rank"] <= 32
assert r["miss"]["32"] == 0 and r["bound_violations"] == 0
PY
```

Expect source `marlin-clk650-20261219-215914-c36fa1`, 53,803 positions, worst rank 5, 999 misses at K=1 and zero at K=32. The test includes tied winners. Top 32 is a feasibility check only. The deployed kernel uses the bound below.

### 7b. The maths

`x` is a hidden state (K = 2,560). `W_i` is token i's 16-bit weight row and `Q_i` its 4-bit version. Split the 2,560 dimensions into 20 groups of 128.

- **Rough score:** `s_i = x · Q_i`
- **Bound:** `|x · W_i − s_i| ≤ Σ_g ‖W_ig − Q_ig‖ · ‖x_g‖`, by Cauchy-Schwarz in each group
- **Rounding allowance:** add `3 · K · 2⁻²⁴ · ‖W_i‖ · ‖x‖` for the FP32 sums, `0.005 · scale_ig · ‖x_g‖` per group for the rounding inside the screen, and `‖x − x16‖ · ‖W_i‖` for what `x` loses in FP16. Multiply the bound's dot product by 1.003, because TF32 drops bits.
- **Floor:** score the best rough token exactly to get `S`. Subtract its own rounding allowance `δ = 3 · K · 2⁻²⁴ · ‖W‖ · ‖x‖`, round to BF16 to get `r`, and take `r − |r|/256`. **Do not skip δ:** the seed and the re-score add numbers in different orders and can round differently.
- **Keep** token i if `s_i + bound_i ≥ floor`. Score the kept tokens exactly, round to BF16, and take the highest. **Ties go to the lowest token id**, as in vLLM.

Every token is either ruled out by the bound or scored exactly, so there is no top K to tune and no fallback.

**Check your intuition.** Suppose the floor is 10. A token with rough score 8 and error at most 1 can reach only 9, so we can skip it. A token with rough score 9 and error at most 1 can reach 10. Keep its block because a tie can change which ID wins.

### 7b-2. What is guaranteed, and why

**Claim.** For the same hidden state `x`, the kernel returns the token that a full scan with the original 16-bit weights returns, when that scan uses the re-score's own FP32 arithmetic, rounds each score to BF16 and breaks ties by the lowest id.

**Assumptions.** Weights and hidden state are finite and nothing overflows. FP32 rounding is IEEE, with `u = 2⁻²⁴`. A tensor-core dot adds with at most one unit in the last place of error per addition, and TF32 changes a value by less than `2⁻¹⁰` of itself. The last two describe the hardware and are assumed, not proved here.

**Notation.** `t_j = x · W_j` is token j's true score, `f_j` its FP32 score in the re-score, and `R_j = bf16(f_j)`. The answer is the lowest id with the largest `R_j`; call that value `R*`.

1. **Sums.** The products of two BF16 numbers are exact in FP32, so in any order of addition `|f_j − t_j| ≤ K·u·‖x‖·‖W_j‖`.
2. **Ceiling.** Split `x · (W_j − Q_j)` into groups and apply Cauchy-Schwarz to each. Adding the allowances above gives a computed bound `U_j ≥ f_j` for every token. Error norms are rounded up when stored.
3. **Floor.** The seed's score `S` and the re-score's `f_seed` are each within `K·u·‖x‖·‖W_seed‖` of `t_seed`. Since `δ` is three times that, `S − δ ≤ f_seed`. Rounding preserves order, so `r = bf16(S − δ) ≤ R_seed ≤ R*`.
4. **Skipping is safe.** A block is skipped only if its largest `U_j` is below `r − |r|/256`. Then `f_j < r − |r|/256` for each of its tokens. That gap is at least half a BF16 step, so `R_j < r ≤ R*`. No skipped token can win or even tie.
5. **So** every token that could win or tie is re-scored, and picking the best of those gives the full scan's answer. ∎

A poor 4-bit copy makes the bound wider and the kernel slower. It cannot make the answer wrong. Two passes **without** the bound, such as re-scoring a fixed top 50, have no such guarantee.

**What this does not cover**
- **Bit-identical output to vLLM's own head.** That head adds in another order, so it can differ when a score sits at a BF16 rounding boundary.
- **Identical text or accuracy from run to run.** Batching changes the hidden states themselves.
- **The FP8 layers.** Their quality is checked by the judge.
- **NaN or infinite hidden states.** They get a valid token id, with no meaning attached.

**Status.** This is a hand derivation, supported by tests. It has not been independently reviewed or formally verified. An earlier version lacked `δ` and was wrong: on heads built to expose it, 1,492 of 98,304 rows lost a tie. No such case was found on Qwen3-4B's own head.

### 7c. The five GPU launches

| Launch | Programs | Work |
|---|---|---|
| Prepare | One per request | Convert `x` to FP16; per group, store its sum and norm |
| **Screen** | One per 64 tokens | Rough scores and bounds. Store the best token per tile and the highest upper bound per 16 tokens |
| Seed | One per request | Score the best rough token exactly; store the floor |
| Re-score | Per request and 512 tokens | Score exactly every 16-token block whose bound reaches the floor |
| Pick | One per request | Best score, lowest token id on ties |

**Verify the shapes.** With 151,936 tokens, expect 2,374 screen tiles of 64 and 9,496 bounds for blocks of 16 per row. A re-score chunk covers 32 blocks. The last chunk is partial and must be masked. A block count above 9,496 indicates a counting or indexing bug.

### 7d. Details that matter

- **Fast 4-bit unpacking.** Store `u = q + 8`. Put the 4 bits into an FP16 number: `(u << 6) | 0x3C00` is exactly `1 + u/16`. Then
  `x · q = 16 (x · v) − 24 · sum(x)`, with `sum(x)` computed once per group. This avoids integer-to-float conversions.
- **Store weights in the order the kernel reads them:** `[tile][group][64 tokens][32 packed values]`, and scales as `[tile][group][64 tokens]`. This made the whole head
  13% faster than row order.
- **Round error norms up**, never down, when storing them as 8-bit. Otherwise the bound is not a bound.
- **Compute the errors from the scales as stored** (FP16), not from the ideal scales.
- **Do not write out the 151,936 scores.** Only the maxima are needed.

Try building it from 7b to 7d first. Appendix A has the tested code if you get stuck or want to compare.

**CPU with Torch.** Run `python -m pytest -q tests/test_head.py`. Every test must pass. A skip means Torch is missing. If a stored norm is too small, check the rounded scale and upward rounding before timing anything. These tests cover packing, bounds and invalid shapes. Only the next check executes the GPU kernel.

### 7e. Correctness

Run every saved hidden state through the kernel, cycling the batch size from 1 to 16.

**GPU.** Use a new cache path for each experiment. An existing file is loaded without rebuilding it.

```bash
python -m kernel.check_head --cache "${session:?}/states.pt" --block-n 64
```

**Gate 7e**
- **Zero** differences from the exact reference: FP32 scores rounded to BF16, lowest id on ties.
- On average only a few blocks are re-scored per request. Original: mean 9.3, median 2, worst 3,817 of 9,496.
- CPU tests pass: packing round-trips, stored norms never understate the error, the bound holds on random inputs.

Expect `mismatches vs exact reference: 0` and `GATE PASS`. The separate PyTorch BF16 comparison was also zero on these inputs. Investigate differences in that second line with `python -m kernel.check_head_ties --cache "$session/states.pt"`. A mismatch against the first reference fails Gate 7e regardless of the second line. The screen reads about 0.205 GB before re-scoring versus 0.778 GB for a full head. This is a byte estimate, not an energy measurement.

**GPU, attack the guarantee.** Real states are easy cases. Run these as well:

```bash
python -m kernel.check_head_adversarial --cache "${session:?}/states.pt"
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --error-exitcode 3 \
  python -m kernel.check_head_memcheck --cache "$session/states.pt"
```

The first compares pruned with unpruned output on extreme scales, near-ties, error-aligned inputs and scores at rounding boundaries. It also breaks the kernel on purpose and must catch every break. Expect `"prune_errors": 0`, `"mutants_survived": []` and `"gate": "PASS"`; the original covered 230,158 rows. `differs_from_cublas` is not zero, because one attack sits exactly on rounding boundaries. Expect 0 errors from the second. Keep PyTorch's memory pool off as shown, or the checker misses small overruns.

### 7f. Energy benchmark

Compare today's head (`F.linear` + argmax), your kernel, Marlin FP8 + argmax and Marlin 4-bit + argmax. The isolated benchmark requested 660 MHz directly. The serving runs requested 650 MHz and observed 660 MHz.

- Capture 50 calls in a CUDA graph, each with a different batch of **real** hidden states. The kernel's work depends on the data.
- Alternate the implementations, changing the order every round. Each block: 3 s of uncounted load, then 10 s measured.
- Take time and energy from the same window. At batch size 8, measure today's head twice per round to see the noise.
- Batch size 8 for 3 rounds; sizes 1, 4 and 10 for 2 rounds.
- For Marlin 4-bit in vLLM 0.35.0, use `marlin_quantize(w.t().contiguous(), scalar_types.uint4b8, 128)`. Plain `int4` is refused.

**GPU.** This appends new blocks to `results/head_bench.jsonl` and creates a new raw directory. Save the printed run ID so that a report never mixes sessions.

```bash
python -m kernel.bench_head run --cache "${session:?}/states.pt" --clock 660 \
  --block-n 64 --chunk 32 --preroll 3 --seconds 10 --rounds 3 --rounds-other 2
```

**CPU, archived benchmark.** The quick check prints the report. To verify the underlying measurements, reconstruct each block from its power samples. Substitute your own run ID for a fresh benchmark with the same design.

```bash
python - headbench-20261226-172143 <<'PY'
import json, math, sys
from harness.energy import integrate_power, read_samples_csv
rows = [r for r in map(json.loads, open("results/head_bench.jsonl")) if r["run_id"] == sys.argv[1]]
for r in rows:                                    # runs before 27 December use the kernel's earlier name
    r["impl"] = r["impl"].replace("certified", "two-pass-cauchy-schwarz")
expected = {(m, i, name) for m in (1, 4, 8, 10) for i in range(3 if m == 8 else 2)
            for name in ("bf16", "two-pass-cauchy-schwarz", "marlin-fp8", "marlin-int4", "bf16-b")
            if m == 8 or name != "bf16-b"}
assert len(rows) == len(expected) and {(r["m"], r["round"], r["impl"]) for r in rows} == expected
for r in rows:
    t0, t1 = r["window_t0"], r["window_t1"]
    samples = read_samples_csv(r["samples_path"])
    assert r["coverage"] >= 0.95 and t1 - t0 >= 10 and r["calls"] > 0
    energy = integrate_power(samples, t0, t1)
    assert math.isclose(energy * 1e6 / r["calls"], r["uj_per_call"], rel_tol=1e-4), r["samples_path"]
print(len(rows), "blocks verified, minimum coverage", min(r["coverage"] for r in rows))
PY
```

Expect 39 blocks and minimum coverage 1.0. The report prints **µJ/call**. Divide by 1,000 to read the table in **mJ/call**. At M=8 the repeat control `bf16-b` differed by only about +0.3% from `bf16`. A large control difference calls for checking clock, temperature and power drift.

Original, batch size 8:

| Head | Time | Energy per call | Against today's head |
|---|---:|---:|---:|
| Today, 16-bit | 1,992 µs | 192 mJ | |
| **Two-Pass Cauchy-Schwarz Filter** | **778 µs** | **70 mJ** | **−63%** |
| Marlin FP8, not exact | 1,050 µs | 97 mJ | −50% |
| Marlin 4-bit, not exact | 589 µs | 57 mJ | −71% |

**Gate 7f.** Averaged over the four batch sizes, the kernel uses at least 30% less energy than today's head and at least 3% less than Marlin FP8.
Original: 64% and 28%. **If it fails, stop and report that.**

Compare the two `two-pass-cauchy-schwarz` summary lines (`certified` in the saved run) against −30% and −3%. The report pairs by round, averages log energy ratios within each batch size, weights the four sizes equally and converts back to percentages. The lower-energy Marlin INT4 row has no exact re-score, so it answers a different correctness question.

## Step 8. The whole system, C

### 8a. Put it into vLLM without editing vLLM

vLLM loads plugins from any folder on `PYTHONPATH` that has a `.dist-info` folder with an entry point:

```
kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py
kernel/vllm_plugin/two_pass_cauchy_schwarz-0.1.dist-info/METADATA           Metadata-Version: 2.1 / Name: two-pass-cauchy-schwarz / Version: 0.1
kernel/vllm_plugin/two_pass_cauchy_schwarz-0.1.dist-info/entry_points.txt   [vllm.general_plugins]
                                                                    two_pass_cauchy_schwarz = two_pass_cauchy_schwarz_plugin:register
```

Each field and each entry-point line goes on its own line. The plugin wraps three methods of `vllm.v1.worker.gpu.model_runner.GPUModelRunner`:

- **`load_model`:** after the original returns, build the head from `self.model.lm_head.weight`, and call it once for each batch size from 1 to 17 so everything compiles
  before serving. Doing it here also lets vLLM count the extra 0.2 GB before it sizes its cache.
- **`sample`:** if every request is plain greedy, return your token in a `SamplerOutput`. Otherwise call the original. "Plain greedy" means temperature 0 and no
  logprobs, penalties, grammar, masked tokens, draft tokens or sharding.

- **`on_target_weights_replaced`:** switch the kernel off for good. Its 4-bit copy no longer matches the weights.

Refuse to start on another vLLM version, with LoRA or on a head with a bias. Silent fallback would mislabel a B run as C.

**Copy the tokens before returning them.** The kernel's output buffer is reused on the next step. Count kernel steps and fallback steps, and write the counts
to a file. Appendix B has the tested plugin.

Config C uses B's exact server arguments. In this checkout `--head two-pass-cauchy-schwarz` sets `TWO_PASS_CAUCHY_SCHWARZ=1`, `TWO_PASS_CAUCHY_SCHWARZ_STATS` and the plugin path **only for the child server**. Never export these globally or the reference run can quietly use the kernel too.

**CPU registration check.** This checks the entry point without loading the model.

```bash
PYTHONPATH="$PWD/kernel/vllm_plugin" python - <<'PY'
from importlib.metadata import entry_points
plugins = entry_points(group="vllm.general_plugins", name="two_pass_cauchy_schwarz")
assert [p.value for p in plugins] == ["two_pass_cauchy_schwarz_plugin:register"]
print("two_pass_cauchy_schwarz entry point found")
PY
```

Expect the entry point message. Discovery alone cannot prove the server used the kernel. Check the log and counters in 8b.

### 8b. Check it inside vLLM

**GPU, verification only.** The helper enables `TWO_PASS_CAUCHY_SCHWARZ_VERIFY=1` for its own process, runs both heads on eligible steps, and sends the 200 questions with eight workers. It uses default clocks. Exclude this session from energy results.

```bash
python -m kernel.check_head_vllm --out "${session:?}/verify"
```

**Inspect even if the command exits nonzero.** Use a distinct directory for every attempt.

```bash
grep -E 'Two-Pass Cauchy-Schwarz Filter active|Two-Pass Cauchy-Schwarz Filter fallback' "${session:?}/verify/server.log"
python -m json.tool "$session/verify/head_stats.json"
```

Look for `Two-Pass Cauchy-Schwarz Filter active`, `verify: true`, positive `filter_steps` and `filter_rows`, and ideally zero `verify_mismatches`. One step can serve several rows. Compare the rows to the number of tokens served. If mismatches occurred, preserve `mismatches.pt` and inspect the actual saved inputs and token IDs.

**Two different checks matter here.** The current [helper](kernel/check_head_vllm.py) prints `GATE PASS` only for zero fallbacks, zero recorded mismatches and rows exceeding 90% of tokens served. Even four startup fallbacks cause `GATE FAIL`. Record that result as printed. Check their timing and temperature in the log before evaluating the runbook rule below. Any unexplained fallback or mismatch stops the experiment.

The [plugin](kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py) saves statistics periodically at 200-step intervals on eligible calls. A final partial interval may be absent. A snapshot proves use, but cannot prove complete coverage or exact final mismatch counts. For a complete new audit, collect final counters at worker shutdown or log every verification step in a separate verification build. Keep that instrumentation out of timed runs.

**Gate 8b**
- Every request step uses the kernel. The original runs reported four startup fallbacks at temperature 0.9. Verify their origin before excluding them.
- **At most about 2 different tokens per 100,000**, each explained. The worklog reports 1 difference in a run serving 53,914 tokens, then 0 in a run serving 53,896.

A difference is acceptable **only** if it is a rounding tie. Recompute both scores in FP64: one must sit within about 0.001 BF16 steps of a rounding boundary.
The two heads add numbers in a different order, so they can round differently there. Anything else is a bug.

**Historical limitation.** The first live mismatch was not captured. A separate stress test reproduced a rounding-boundary case, but cannot identify the cause of the original mismatch. The archived energy runs below can be checked independently. They do not establish that every live difference was explained.

**GPU, heavier traffic.** This sends up to 48 requests at once, then a mix of greedy, sampled, log-probability and dropped requests, and replays any mismatch in FP64:

```bash
python -m kernel.check_head_vllm_stress --out "${session:?}/stress" --cache "$session/states.pt"
```

Expect `"gate": "PASS"`. The final kernel gave 0 mismatches in 87,657 tokens (`results/raw/headstress-20261226-171820`).

### 8c. Measure B and C

Six full runs in the order **B C C B B C**. The only difference is the kernel. Judge all six.

**GPU, fresh measurements only after the checks above.** Use an empty series file. The subshell stops on a command failure. After an interrupted series, preserve every attempt and choose a fresh session for the next full series.

```bash
(
  set -eu
  unset TWO_PASS_CAUCHY_SCHWARZ TWO_PASS_CAUCHY_SCHWARZ_VERIFY TWO_PASS_CAUCHY_SCHWARZ_STATS
  file="${session:?}/bc.jsonl"
  test ! -e "$file" || { echo "Series already exists: $file"; exit 1; }
  for config in B C C B B C; do
    args=(--label B-marlin)
    if [[ $config == C ]]; then args=(--label C-two-pass-cauchy-schwarz --head two-pass-cauchy-schwarz); fi
    python -m harness.run "${args[@]}" --out "$file" --clock 650 --quant fp8 \
      --trace trace/trace_r1.5.jsonl --extra --linear-backend marlin
  done
)
```

**CPU, verify the comparison.** Run as written for the archive. For a fresh series on the matching setup, substitute `"$session/bc.jsonl"` on the first line. The judge prints savings against **A**. The calculation below uses the same session's **B** as the denominator for the kernel saving. It reconstructs energy from judged J/correct and the judged correct count.

```bash
python - results/c_repeats_floorfix.jsonl <<'PY'
import json, subprocess, sys
from pathlib import Path
from statistics import mean

file = sys.argv[1]
rows = list(map(json.loads, open(file)))
result = json.loads(subprocess.check_output([
    sys.executable, "-m", "judge.judge", "--baseline", "results/baseline_r1.5.jsonl",
    "--candidates", file, "--json"]))
assert result["frozen"] and result["baseline"]["qualified"]
verdicts = {v["run_id"]: v for v in result["verdicts"]}
assert len(rows) == len(verdicts) == len({r["run_id"] for r in rows}) == 6
groups = {"B": [], "C": []}
for label, r in zip("BCCBBC", rows):
    rid = r["run_id"]
    v = verdicts[rid]
    assert v["passed"] and r["n_errors"] == 0, (rid, v["failed_checks"])
    assert r["power_source"] == "NVML_FI_DEV_POWER_INSTANT" and r["start_temp_c"] <= 50
    cfg = r["config"]
    assert cfg.get("head") in (("two-pass-cauchy-schwarz", "certified") if label == "C" else (None,))   # "certified": earlier name
    assert cfg["clock_mhz"] == 650 and cfg["quant"] == "fp8"
    assert cfg["extra_args"] == ["--linear-backend", "marlin"]
    assert {**cfg, "head": None, "label": ""} == {**rows[0]["config"], "head": None, "label": ""}
    folder = Path(r["outputs_path"]).parent
    cmd = (folder / "cmd.txt").read_text()
    assert ("TWO_PASS_CAUCHY_SCHWARZ=1" in cmd or "CERTIFIED_HEAD=1" in cmd) == (label == "C")
    if label == "C":
        stats = json.loads((folder / "head_stats.json").read_text())
        steps = stats.get("filter_steps", stats.get("certified_steps", 0))
        assert stats["verify"] is False and steps > 0
        print(rid, "recorded steps", steps, "fallbacks", stats["fallback_steps"])
    m = v["metrics"]
    jpc = v["j_per_correct"]
    groups[label].append((jpc * m["n_correct"], jpc, m["p95_e2e_s"]))

for i, metric in enumerate(("GPU J", "J/correct", "p95 s")):
    b, c = ([row[i] for row in groups[g]] for g in "BC")
    print(f"{metric}: B {mean(b):.2f}, C {mean(c):.2f}, reduction {1-mean(c)/mean(b):.1%}")
    if i < 2:
        print(f"Worst C {max(c):.2f} < best B {min(b):.2f}?", max(c) < min(b))
PY
```

Expect three C snapshots showing 8,396 recorded filter steps and four fallbacks each, with verification disabled. `verify_mismatches: null` means comparison was off. The saved counters alone cannot classify fallbacks. For new runs, also check the logs and dispatch evidence from Step 8b.

| What the calculation prints | B mean | C mean | Reduction |
|---|---:|---:|---:|
| GPU J per replay | 10,269.90 | 9,970.20 | 2.9% |
| J/correct | 56.74 | 54.69 | 3.6% |
| p95 seconds | 8.77 | 7.81 | 10.9% |

**Gate 8c.** All six pass the judge, the kernel handled every request step, and **both** range checks print `True`. The original rule requires C's worst run below B's best in total energy **and** J/correct. If either overlaps, report
"not separable from noise".

| Run | Energy | J per correct | p95 |
|---|---:|---:|---:|
| B | 10,307 / 10,236 / 10,266 J | 56.9 / 56.6 / 56.7 | 8.79 / 8.83 / 8.69 s |
| C | 9,952 / 10,015 / 9,944 J | 54.7 / 55.6 / 53.8 | 7.89 / 7.97 / 7.58 s |

The margin is thin: C's worst and B's best are only 2.2% apart in energy and 1.6% in J/correct. With a noisier machine, use more runs, and decide how many before you start.

## Step 9. Not done in the original

These would make the result stronger. Items 2 to 4 were not finished when this was written.

1. **Held-out questions: done, pass rule not met.** On 200 new questions C used 1.9% less energy than B, with 6.7% lower p95 (`results/c_heldout_r1.5.jsonl`). Every C run used less than every B run. But one B run and one C run failed the quality check by one answer (185 correct, about 185.3 needed), so only 4 of 6 runs pass.
2. **3 requests/s** (`trace.jsonl`): the same.
3. **C at a lower clock.** C's p95 is 7.81 s against a 9.18 s limit, so there may be room.
4. **A second model.** The head is a larger share of a smaller model such as Qwen3-0.6B.

**CPU, verify the available baselines first.** These commands only check A. They establish the reference for future B/C runs.

```bash
for base in results/baseline_heldout_r1.5.jsonl results/baseline.jsonl; do
  python -m judge.judge --baseline "$base" --candidates "$base"
done
```

Expect three passes per baseline, around 89.1 J/correct for new questions and 47.1 J/correct at 3 requests/s. For a fresh evaluation give `harness.run` the explicit `--trace` path, use separate output files per workload and judge each against its matching baseline. The direct harness has no `--experiment` option. Report a lower-clock C separately as C*. A second model needs its own experiment.

## 10. What you may claim

| Claim | Allowed after |
|---|---|
| "Settings cut energy per correct answer by about 37–38%" | Gates 3, 4, 5 |
| "The head kernel uses about 64% less energy per call than the 16-bit head" | Gates 7e, 7f |
| "The kernel cuts whole-run energy by about 3% beyond the best settings" | Gate 8c |
| "Same token as the full 16-bit head for the same hidden state, except where vLLM's own head rounds a near-tie differently" | 7b-2, Gates 7e, 8b |

**Do not claim:** 64% for the whole system; always identical tokens; better accuracy (C's extra correct answers are within chance); that it beats Marlin 4-bit
on energy; or anything on GPUs, models or workloads you did not test. The idea of a rough scan followed by an exact check is not new.

**Report both metrics.** The primary project metric is J/correct. Give whole-replay GPU joules alongside it to isolate the change in energy from changes in the number of correct answers. State the workload, GPU, repeats, p95, judge verdicts and any incomplete verification. A head-only energy saving applies to just one part of each step.

## 11. Common problems

| Symptom | Cause and fix |
|---|---|
| Energy far too high or low | You used the NVML energy counter. Integrate power instead |
| Power drops to about 50 W and everything slows | The laptop is on battery. Discard the run |
| `import trace` fails, or odd import errors | You added `trace/__init__.py`. Remove it, and run everything as `python -m package.module` |
| Same config, different answer text each run | Normal. Timing changes how requests are batched. Compare accuracy, not text |
| Kernel benchmark shows more bandwidth than the GPU has | The weights fit in the GPU's cache. Rotate through several copies until they exceed it several times |
| Short tests show lower energy than long ones | Power takes about 2 s to settle. Use an uncounted lead-in |
| `neg` or similar fails on FP8 tensors | PyTorch lacks many FP8 operations. View the tensor as `uint8` and flip the sign bit |
| A percentage looks slightly off | You averaged log-ratios and printed them as percentages. Convert with `exp(x) − 1` |
| Plugin does nothing | Check that `TWO_PASS_CAUCHY_SCHWARZ=1` is set, and look for "Two-Pass Cauchy-Schwarz Filter active" in the server log |

---

## Appendix A. Tested kernel: `kernel/head.py`

Use it as `head = TwoPassCauchySchwarzFilter(lm_head_weight_bf16)`, then `tokens = head(hidden_states_bf16)`. The result is a view of a reused buffer.

```python
"""
kernel/head.py — PURPOSE
========================
Two-Pass Cauchy-Schwarz Filter (worklog 2026-12-26): returns the token the BF16 head would pick, reading int4 weights for almost
everything.

    screen  s_i = x . Q_i          int4 weights, one FP16 scale per 128; all tokens
    bound   |x . W_i - s_i| <= sum_g (||W_ig - Q_ig|| + ROUND * scale_ig) * ||x16_g||       (Cauchy-Schwarz per 128 dimensions,
                               + (SLACK * ||x|| + ||x - x16||) * ||W_i||                    plus every rounding the screen can make)
    seed    exact score of the screen's winner, less its own rounding error -> floor: anything below it cannot be the BF16 argmax
    rescore every 16-token block whose upper bound reaches the floor, with the original BF16 weights

So the result does not depend on a top-K guess and needs no fallback: a token is skipped only if the bound rules it out. Logits
are never written. Ties after BF16 rounding go to the lowest index.

What the bound covers, term by term (kernel/check_head_adversarial.py attacks each one):
  quantization   W - Q, with Q built from the scales as stored in FP16; error norms are rounded UP into uint8.
  ROUND          rounding inside the screen. Per group, with u = 2^-24 and everything in units of scale * ||x16_g||_1:
                 16 * (4 tensor-core dots of 32 exact products, each add off by at most one ulp = 2u, |v| < 1.9375: 31 * 2 * 1.9375,
                 plus 3 adds of the partial dots: 3 * 1.9375) + 24 * (127 for the FP32 sum of x, 1 for the product) + about 20 for
                 the last subtract and multiply = about 5107 u. With ||.||_1 <= sqrt(128) ||.||_2 that is 0.0034; ROUND is 0.005.
  x - x16        the screen reads x in FP16. Values above 65504 are clamped and values below 2^-17 can lose bits; the exact
                 difference enters the bound, so such rows are rescored more widely instead of being scored wrongly.
  SLACK          FP32 summation of an exact score (K u in the worst case, whatever the order) and of the screen's group terms: 3 K u.
  floor          the seed and the rescore add the same K products in different orders, so each can be K u * ||x|| * ||w|| away from the
                 true score and they can round to different BF16 values. The seed therefore gives up SLACK * ||x|| * ||w_seed|| before it
                 rounds: its floor is never above what the rescore will find. (Without this, a head whose weights are exact in int4
                 lost 5 ties in 1.5 million rows: worklog 2026-12-26, seed_floor_probe.)
  BOUND_UP       the bound's dot product runs on tensor cores in TF32, which keeps 11 significant bits of each operand: a norm
                 changes by less than 2^-10 of its value, whether TF32 truncates or rounds. The uint8 error norms are exact and
                 every term is >= 0, so the sum is at least (1 - 2^-10) of the true one, minus at most 32 ulps for the 32 FP32
                 additions. 1 / (1 - 2^-10) = 1.00098; BOUND_UP is 1.003. (An IEEE FP32 dot needs no factor but runs without
                 tensor cores: +111 us per call, headbench-20261226-134030.)
A NaN compares as "cannot rule out", so a block is skipped only on a true `ub < floor`. Rows with NaN or infinite scores have no
defined answer: they get a valid token id and do not disturb the other rows. pack() refuses weights it cannot bound (NaN, infinite,
or too large for an FP16 scale).

int4 unpacking: nibble u = q + 8 is OR-ed into FP16 mantissa bits, giving v = 1 + u/16 without an int -> float conversion. Then
q = 16 v - 24, so  x . q = 16 (x . v) - 24 sum(x),  and sum(x) per group is computed once per row.

`pack()` is pure PyTorch and runs on the CPU too (tests/test_head.py).
"""
from __future__ import annotations

from dataclasses import dataclass

GROUP = 128                       # weights per scale, and dimensions per bound term
SUB = 16                          # tokens per rescore block
ROUND = 0.005                     # rounding inside the screen, as a multiple of scale * ||x_g|| per group (derivation above)
BOUND_UP = 1.003                  # the TF32 dot of the bound can lose up to 2^-10 of it (derivation above)
SEED_BLOCK = 4096                 # tiles per row the seed kernel can hold (N <= SEED_BLOCK * block_n)


def slack(k: int) -> float:
    """SLACK: FP32 summation error of the exact scores over K dimensions, as a multiple of ||w|| ||x|| (derivation above)."""
    return 3 * k * 2.0**-24


@dataclass
class Head:
    w: object                     # [N, K]        bf16, the original weights
    q: object                     # [T, G, BN, 32] int16, four nibbles each: element j of a group holds k = j, j+32, j+64, j+96
    s: object                     # [T, G, BN]     fp16 scale. T tiles of BN tokens; tile-major order means each loop step of the
                                  #                screen reads one contiguous block instead of BN scattered pieces
    e: object                     # [N, 32]       uint8 error norms per group; column G holds ||w|| (rounded up)
    e_unit: object                # [32]          fp32 value of one uint8 step per column


def pack(w, block_n: int = 64) -> Head:
    import torch

    n, k = w.shape
    g = k // GROUP
    if k % GROUP or g >= 32:
        raise ValueError(f"K = {k} must be a multiple of {GROUP} with fewer than 32 groups")
    if n % SUB or block_n % SUB:
        raise ValueError(f"N = {n} and block_n = {block_n} must be multiples of {SUB}")
    qs, ss, es = [], [], []
    for part in w.split(16384):                                       # keeps the FP32 temporaries small
        f = part.float().reshape(-1, g, GROUP)
        peak = f.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best_q, best_s, best_e = None, None, None
        for clip in (1.0, 0.9, 0.8, 0.7, 0.6):
            s = (peak * clip / 7).to(torch.float16).float()
            q = (f / s).round().clamp(-7, 7)
            e = (q * s - f).square().sum(-1, keepdim=True)
            if best_q is None:
                best_q, best_s, best_e = q, s, e
            else:
                better = e < best_e
                best_q, best_s, best_e = torch.where(better, q, best_q), torch.where(better, s, best_s), torch.minimum(e, best_e)
        u = (best_q + 8).to(torch.int32).reshape(-1, g, 4, 32)
        word = u[:, :, 0] | u[:, :, 1] << 4 | u[:, :, 2] << 8 | u[:, :, 3] << 12
        qs.append(torch.where(word > 32767, word - 65536, word).to(torch.int16).reshape(-1, g, 32))
        ss.append(best_s[..., 0].to(torch.float16))
        es.append(torch.cat([best_e[..., 0].sqrt() * 1.0001 + ROUND * best_s[..., 0], f.flatten(1).norm(dim=1, keepdim=True) * 1.01], 1))
    e = torch.cat(es)
    if not torch.isfinite(e).all():
        raise ValueError("weights that are NaN, infinite or too large for an FP16 scale (|w| > 458,000) cannot be bounded")
    unit = (e.amax(0) / 255).clamp_min(1e-30)
    e8 = (e / unit).ceil().clamp(0, 255).to(torch.uint8)
    cols, rows = 32 - e8.shape[1], -n % block_n                       # pad to 32 columns, and to whole tiles
    F = torch.nn.functional.pad
    q = F(torch.cat(qs), (0, 0, 0, 0, 0, rows)).reshape(-1, block_n, g, 32).transpose(1, 2).contiguous()
    sc = F(torch.cat(ss), (0, 0, 0, rows)).reshape(-1, block_n, g).transpose(1, 2).contiguous()
    return Head(w, q, sc, F(e8, (0, cols, 0, rows)), F(unit, (0, cols)))


def unpack(h: Head):
    """Dequantized weights in FP32 (tests only)."""
    import torch

    n, k = h.w.shape
    g = k // GROUP
    word = h.q.to(torch.int32).transpose(1, 2).reshape(-1, g, 1, 32)[:n] & 0xFFFF
    s = h.s.float().transpose(1, 2).reshape(-1, g, 1)[:n]
    u = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2)
    return ((u - 8).float().reshape(n, g, GROUP) * s).reshape(n, k)


_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def head_prep(x_ptr, unit_ptr, x16_ptr, sum_ptr, norm_ptr, sx, K, G: tl.constexpr, GROUP: tl.constexpr, SLACK: tl.constexpr):
        # one program per row: FP16 activations (clamped to FP16's range), their sum per group, and their norm per group in
        # units of the uint8 error norms. The last column carries the FP32 slack and whatever the FP16 copy lost: ||x - x16||.
        m = tl.program_id(0)
        total = 0.0
        lost = 0.0
        for g in range(G):
            offs = g * GROUP + tl.arange(0, GROUP)
            f = tl.load(x_ptr + m * sx + offs).to(tl.float32)
            x16 = tl.clamp(f, -65504.0, 65504.0).to(tl.float16)
            tl.store(x16_ptr + m * K + offs, x16)
            c = x16.to(tl.float32)
            d = f - c
            lost += tl.sum(d * d, axis=0)
            total += tl.sum(f * f, axis=0)
            tl.store(sum_ptr + m * G + g, tl.sum(c, axis=0))
            tl.store(norm_ptr + m * 32 + g, tl.sqrt(tl.sum(c * c, axis=0)) * 1.0001 * tl.load(unit_ptr + g))
        # + TINY inside the roots: squares below 1e-38 underflow, so a sum of them can read as zero
        tl.store(norm_ptr + m * 32 + G, (tl.sqrt(total + 1.0e-30) * SLACK + tl.sqrt(lost + 1.0e-30) * 1.0001) * tl.load(unit_ptr + G))
        for g in range(G + 1, 32):
            tl.store(norm_ptr + m * 32 + g, 0.0)

    @triton.jit
    def head_screen(x16_ptr, sum_ptr, norm_ptr, q_ptr, s_ptr, e_ptr, top_ptr, idx_ptr, ub_ptr, M, N, K, TILES, SUBS,
                    G: tl.constexpr, BN: tl.constexpr, SUB: tl.constexpr, GROUP: tl.constexpr, BOUND_UP: tl.constexpr):
        pn = tl.program_id(0)
        pm = tl.program_id(1)
        rows = pm * 16 + tl.arange(0, 16)
        mm = rows < M
        toks = pn * BN + tl.arange(0, BN)
        nm = toks < N
        c = tl.arange(0, 32)
        acc = tl.zeros((16, BN), dtype=tl.float32)
        for g in range(G):
            word = tl.load(q_ptr + (pn * G + g) * (BN * 32) + tl.arange(0, BN)[:, None] * 32 + c[None, :])
            s = tl.load(s_ptr + (pn * G + g) * BN + tl.arange(0, BN)).to(tl.float32)
            xs = tl.load(sum_ptr + rows * G + g, mask=mm, other=0.0)
            base = x16_ptr + rows[:, None] * K + g * GROUP + c[None, :]
            v0 = (((word << 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part = tl.dot(tl.load(base, mask=mm[:, None], other=0.0), tl.trans(v0))
            v1 = (((word << 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 32, mask=mm[:, None], other=0.0), tl.trans(v1))
            v2 = (((word >> 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 64, mask=mm[:, None], other=0.0), tl.trans(v2))
            v3 = (((word >> 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 96, mask=mm[:, None], other=0.0), tl.trans(v3))
            acc += (16.0 * part - 24.0 * xs[:, None]) * s[None, :]
        xn = tl.load(norm_ptr + rows[:, None] * 32 + c[None, :], mask=mm[:, None], other=0.0)
        en = tl.load(e_ptr + toks[:, None] * 32 + c[None, :]).to(tl.float32)
        bound = tl.dot(xn, tl.trans(en), input_precision="tf32") * BOUND_UP          # TF32 drops 13 bits of each norm: BOUND_UP
        acc = tl.where(nm[None, :], acc, float("-inf"))
        tl.store(top_ptr + rows * TILES + pn, tl.max(acc, axis=1), mask=mm)
        tl.store(idx_ptr + rows * TILES + pn, pn * BN + tl.argmax(acc, axis=1), mask=mm)
        ub = tl.max(tl.reshape(acc + bound, (16, BN // SUB, SUB)), axis=2)
        subs = pn * (BN // SUB) + tl.arange(0, BN // SUB)
        tl.store(ub_ptr + rows[:, None] * SUBS + subs[None, :], ub, mask=mm[:, None] & (subs < SUBS)[None, :])

    @triton.jit
    def head_seed(x_ptr, w_ptr, norm_ptr, e_ptr, top_ptr, idx_ptr, floor_ptr, sx, TILES, N, K: tl.constexpr, G: tl.constexpr,
                  BLOCK: tl.constexpr, BK: tl.constexpr, FLOOR_SLACK: tl.constexpr):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        t = tl.minimum(tl.argmax(tl.load(top_ptr + m * TILES + offs, mask=offs < TILES, other=float("-inf")), axis=0), TILES - 1)
        tok = tl.minimum(tl.load(idx_ptr + m * TILES + t), N - 1).to(tl.int64)       # the clamps only matter if the screen saw NaN
        score = 0.0
        for k0 in range(0, K, BK):                                        # BK divides K: nothing is read past the row
            ks = k0 + tl.arange(0, BK)
            score += tl.sum(tl.load(x_ptr + m * sx + ks).to(tl.float32) * tl.load(w_ptr + tok * K + ks).to(tl.float32), axis=0)
        # the rescore adds the same products in another order: give up SLACK * ||x|| * ||w|| so that r is never above its result
        delta = tl.load(norm_ptr + m * 32 + G) * tl.load(e_ptr + tok * 32 + G).to(tl.float32) * FLOOR_SLACK
        r = (score - delta).to(tl.bfloat16).to(tl.float32)
        tl.store(floor_ptr + m, r - tl.maximum(tl.abs(r) * 0.00390625, 1.0e-40))   # minus at least half a BF16 step

    @triton.jit
    def head_rescore(x_ptr, w_ptr, ub_ptr, floor_ptr, best_ptr, tok_ptr, cnt_ptr, sx, SUBS, CHUNKS, K: tl.constexpr,
                     CHUNK: tl.constexpr, SUB: tl.constexpr, BK: tl.constexpr):
        m = tl.program_id(0)
        c = tl.program_id(1)
        subs = c * CHUNK + tl.arange(0, CHUNK)
        # skipped only if PROVABLY below the floor: a NaN bound or floor compares false and the block is rescored
        below = tl.load(ub_ptr + m * SUBS + subs, mask=subs < SUBS, other=0.0) < tl.load(floor_ptr + m)
        hit = tl.where(below, 0, 1) * (subs < SUBS).to(tl.int32)
        count = tl.sum(hit, axis=0)
        best = float("-inf")
        tok = 2147483647
        for _ in range(count):
            j = tl.argmax(hit, axis=0)
            hit = tl.where(tl.arange(0, CHUNK) == j, 0, hit)
            first = (c * CHUNK + j) * SUB
            rows = first.to(tl.int64) + tl.arange(0, SUB)
            score = tl.zeros((SUB,), dtype=tl.float32)
            for k0 in range(0, K, BK):
                ks = k0 + tl.arange(0, BK)
                x = tl.load(x_ptr + m * sx + ks).to(tl.float32)
                score += tl.sum(x[None, :] * tl.load(w_ptr + rows[:, None] * K + ks[None, :]).to(tl.float32), axis=1)
            r = score.to(tl.bfloat16).to(tl.float32)
            top = tl.max(r, axis=0)
            at = tl.min(tl.where(r == top, first + tl.arange(0, SUB), 2147483647), axis=0)
            tok = tl.where(top > best, at, tl.where(top == best, tl.minimum(at, tok), tok))
            best = tl.maximum(best, top)
        tl.store(best_ptr + m * CHUNKS + c, best)
        tl.store(tok_ptr + m * CHUNKS + c, tok)
        tl.store(cnt_ptr + m * CHUNKS + c, count)

    @triton.jit
    def head_pick(best_ptr, tok_ptr, out_ptr, score_ptr, CHUNKS, N, BLOCK: tl.constexpr):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        b = tl.load(best_ptr + m * CHUNKS + offs, mask=offs < CHUNKS, other=float("-inf"))
        t = tl.load(tok_ptr + m * CHUNKS + offs, mask=offs < CHUNKS, other=2147483647)
        top = tl.max(b, axis=0)
        out = tl.min(tl.where(b == top, t, 2147483647), axis=0)
        tl.store(out_ptr + m, tl.where(out < N, out, 0))                  # NaN scores: still a valid id
        tl.store(score_ptr + m, top)

    _K = (head_prep, head_screen, head_seed, head_rescore, head_pick)
    return _K


class TwoPassCauchySchwarzFilter:
    """Reusable buffers + the five launches. `block_n` (64 or 128) and `chunk` are the only tunables."""

    def __init__(self, w, max_m: int = 16, block_n: int = 64, chunk: int = 32, num_warps: int = 4):
        import torch

        self.h = pack(w, block_n)
        self.n, self.k = w.shape
        self.g = self.k // GROUP
        self.slack, self.floor_slack = slack(self.k), 1.0                 # floor_slack = 0 is a mutant of the adversarial suite
        self.block_n, self.chunk, self.num_warps, self.max_m = block_n, chunk, num_warps, max_m
        self.tiles, self.subs = -(-self.n // block_n), self.n // SUB
        self.chunks = -(-self.subs // chunk)
        if self.tiles > SEED_BLOCK:
            raise ValueError("too many tiles for the seed kernel")
        # the exact dots walk K in steps that divide it (512 and 256 for K = 2560), so they never read past a row
        self.seed_bk = next(b for b in (512, 256, 128) if self.k % b == 0)
        self.rescore_bk = next(b for b in (256, 128) if self.k % b == 0)
        f = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=w.device)        # noqa: E731
        self.x16, self.sum, self.norm = f(max_m, self.k, t=torch.float16), f(max_m, self.g), f(max_m, 32)
        self.top, self.idx = f(max_m, self.tiles), f(max_m, self.tiles, t=torch.int32)
        self.ub, self.floor = f(max_m, self.subs), f(max_m)
        self.best, self.tok, self.cnt = f(max_m, self.chunks), f(max_m, self.chunks, t=torch.int32), f(max_m, self.chunks, t=torch.int32)
        self.out, self.score = f(max_m, t=torch.int32), f(max_m)

    @property
    def bytes_read(self) -> int:
        """Screening weights, scales and bounds per call (rescoring comes on top)."""
        return sum(t.numel() * t.element_size() for t in (self.h.q, self.h.s, self.h.e))

    def __call__(self, x, prune: bool = True):
        """
        x: bf16 [M, K]. Returns int32 [M] token ids (a view of an internal buffer) ; self.score holds the BF16 scores.
        prune=False rescores every block with the same arithmetic: the reference the tests compare against.
        """
        import torch

        m, k = x.shape
        if k != self.k or m > self.max_m or x.stride(1) != 1 or x.dtype != torch.bfloat16:
            raise ValueError(f"x {tuple(x.shape)} {x.dtype} does not fit this head (bf16, K {self.k}, max M {self.max_m})")
        if m == 0:
            return self.out[:0]
        prep, screen, seed, rescore, pick = _kernels()
        h, g, sx = self.h, self.g, x.stride(0)
        prep[(m,)](x, h.e_unit, self.x16, self.sum, self.norm, sx, k, G=g, GROUP=GROUP, SLACK=self.slack)
        screen[(self.tiles, -(-m // 16))](self.x16, self.sum, self.norm, h.q, h.s, h.e, self.top, self.idx, self.ub, m, self.n, k,
                                         self.tiles, self.subs, G=g, BN=self.block_n, SUB=SUB, GROUP=GROUP, BOUND_UP=BOUND_UP,
                                         num_warps=self.num_warps)
        seed[(m,)](x, h.w, self.norm, h.e, self.top, self.idx, self.floor, sx, self.tiles, self.n, K=k, G=g, BLOCK=SEED_BLOCK,
                   BK=self.seed_bk, FLOOR_SLACK=self.floor_slack)
        if not prune:
            self.floor[:m] = float("-inf")
        rescore[(m, self.chunks)](x, h.w, self.ub, self.floor, self.best, self.tok, self.cnt, sx, self.subs, self.chunks, K=k,
                                 CHUNK=self.chunk, SUB=SUB, BK=self.rescore_bk)
        block = 1 << (self.chunks - 1).bit_length()
        pick[(m,)](self.best, self.tok, self.out, self.score, self.chunks, self.n, BLOCK=block)
        return self.out[:m]
```

## Appendix B. Tested plugin: `kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py`

Written for vLLM 0.35.0.

```python
"""
kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py — PURPOSE
=====================================================
Runs kernel/head.py inside vLLM 0.35.0 (config C) through vLLM's own plugin mechanism; no vLLM file is edited. vLLM finds the plugin
when this folder is on PYTHONPATH (the .dist-info folder declares the entry point), and it does nothing unless TWO_PASS_CAUCHY_SCHWARZ=1.
harness/run.py sets both for `--head two-pass-cauchy-schwarz`.

Only the last step of decoding changes: hidden states -> token. It is used when every request in the batch is plain greedy: temperature 0
and no logprobs, penalties, grammar, masks, speculation or sharding. Any other batch takes vLLM's normal path, untouched.

It refuses to start (an error, not a silent fallback) on another vLLM version, with LoRA, or on an output head it cannot bound. If vLLM
replaces the weights while serving (reload or weight transfer), the packed copy is stale: the head switches off and vLLM's own path runs.

TWO_PASS_CAUCHY_SCHWARZ_STATS=<file.json>   how many steps used the kernel and how many fell back (proof that it really ran)
TWO_PASS_CAUCHY_SCHWARZ_VERIFY=1            also run vLLM's own head on every step and count different tokens (never for energy runs)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VLLM = "0.35.0"                   # the plugin replaces two methods of an internal class: checked against this version only
MAX_M = 64
EVERY = 200                       # steps between writes of the stats file


def eligible(runner, hidden_states, batch, grammar) -> bool:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s, head = runner.sampler, runner._head
    if head is None or hidden_states.dtype != head.h.w.dtype or hidden_states.shape[-1] != head.k:
        return False
    if (grammar is not None or runner.batch_sharder is not None or runner.masked_token_ids is not None or type(s) is not Sampler
            or batch.num_reqs == 0 or batch.num_draft_tokens != 0 or batch.logits_indices.shape[0] != batch.num_reqs
            or batch.num_reqs > MAX_M or s.trace_replay_state is not None or s.compute_nans or s.return_sampling_mask):
        return False
    idx = batch.idx_mapping_np
    return bool((s.sampling_states.temperature.np[idx] == 0.0).all() and not s.needs_logits_processing[idx].any()
                and s.get_logprobs_dims(idx) is None)


def register() -> None:
    if os.environ.get("TWO_PASS_CAUCHY_SCHWARZ") != "1":
        return
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    import torch
    import vllm
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from kernel.head import TwoPassCauchySchwarzFilter

    if vllm.__version__.split("+")[0] != VLLM:
        raise RuntimeError(f"Two-Pass Cauchy-Schwarz Filter: written for vLLM {VLLM}, found {vllm.__version__}. Unset TWO_PASS_CAUCHY_SCHWARZ to serve without it")
    if getattr(GPUModelRunner, "_two_pass_cauchy_schwarz", False):
        return
    GPUModelRunner._two_pass_cauchy_schwarz = True
    log = init_logger("vllm.two_pass_cauchy_schwarz")
    verify = os.environ.get("TWO_PASS_CAUCHY_SCHWARZ_VERIFY") == "1"
    stats_path = os.environ.get("TWO_PASS_CAUCHY_SCHWARZ_STATS")
    load_model, sample, replaced = GPUModelRunner.load_model, GPUModelRunner.sample, GPUModelRunner.on_target_weights_replaced

    def patched_load(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        w = self.model.lm_head.weight
        proc = self.model.logits_processor
        if (self.lora_config is not None or getattr(self.model.lm_head, "bias", None) is not None or w.dtype != torch.bfloat16
                or w.shape[0] != self.vocab_size or proc.scale != 1.0 or proc.soft_cap is not None):
            raise RuntimeError(f"Two-Pass Cauchy-Schwarz Filter: unsupported lm_head {tuple(w.shape)} {w.dtype} (or LoRA, a bias, scaled logits)")
        with torch.inference_mode():
            self._head = TwoPassCauchySchwarzFilter(w.data, max_m=MAX_M)
            for m in range(1, 18):                                  # compile every launch variant before serving
                self._head(torch.ones(m, w.shape[1], dtype=torch.bfloat16, device=w.device))
        self._head_stats = {"filter_steps": 0, "filter_rows": 0, "fallback_steps": 0, "verify": verify, "verify_mismatches": None}
        self._head_cases = []
        self._head_bad = torch.zeros((), dtype=torch.int64, device=w.device)
        log.info("Two-Pass Cauchy-Schwarz Filter active: screen reads %.3f GB per step instead of %.3f GB", self._head.bytes_read / 1e9, w.numel() * 2 / 1e9)
        return out

    def patched_replaced(self):
        if self._head is not None:
            log.warning("Two-Pass Cauchy-Schwarz Filter switched off: the model's weights were replaced, its packed copy is stale")
            self._head = None
        return replaced(self)

    def patched_sample(self, hidden_states, input_batch, grammar_output):
        st = self._head_stats
        if not eligible(self, hidden_states, input_batch, grammar_output):
            st["fallback_steps"] += 1
            if verify:
                idx = input_batch.idx_mapping_np
                log.info("Two-Pass Cauchy-Schwarz Filter fallback: reqs %s, logits %s, temperature %s, processing %s", input_batch.num_reqs,
                         tuple(input_batch.logits_indices.shape), self.sampler.sampling_states.temperature.np[idx][:4],
                         self.sampler.needs_logits_processing[idx][:4])
            return sample(self, hidden_states, input_batch, grammar_output)
        tokens = self._head(hidden_states[input_batch.logits_indices]).to(torch.int64)     # a copy: the buffer is reused next step
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.req_states.prefill_len.gpu)
        st["filter_steps"] += 1
        st["filter_rows"] += int(input_batch.num_reqs)
        if verify:
            ref = sample(self, hidden_states, input_batch, grammar_output)[0].sampled_token_ids[:, 0]
            wrong = (ref != tokens).nonzero()[:, 0].tolist()
            self._head_bad += len(wrong)
            if wrong and stats_path:
                x = hidden_states[input_batch.logits_indices]
                logits = self.model.compute_logits(x)
                for i in wrong:                                      # everything needed to replay the case offline
                    self._head_cases.append({"m": len(x), "row": i, "x": x.cpu(), "ref": int(ref[i]), "ours": int(tokens[i]),
                                             "ref_logits": (float(logits[i, ref[i]]), float(logits[i, tokens[i]]))})
                torch.save(self._head_cases, Path(stats_path).with_name("mismatches.pt"))
        if stats_path and (st["filter_steps"] + st["fallback_steps"]) % EVERY == 0:
            if verify:
                st["verify_mismatches"] = int(self._head_bad)
            Path(stats_path).write_text(json.dumps(st) + "\n")
        out = SamplerOutput(sampled_token_ids=tokens.view(-1, 1), logprobs_tensors=None, num_nans=None, num_sampled=num_sampled,
                            num_rejected=num_rejected, sampling_mask_tensors=None)
        return out, num_sampled, num_rejected

    GPUModelRunner._head = None                                         # until load_model has packed one
    GPUModelRunner.load_model, GPUModelRunner.sample = patched_load, patched_sample
    GPUModelRunner.on_target_weights_replaced = patched_replaced
```
