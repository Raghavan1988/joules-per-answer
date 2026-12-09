"""
trace/make_trace.py — PURPOSE
=============================
Builds the FIXED request trace once. The output is committed and never regenerated after Phase 1 freeze.

A trace is a JSONL file, one request per line:
    {"id": "gsm8k-0042", "messages": [...chat messages...], "gold": "18", "arrival_s": 1.734,
     "max_tokens": 512, "ignore_eos": false}
plus a sidecar  <name>.meta.json  with the seed, rate, dataset and counts, so the trace explains itself.

Workloads:
  gsm8k   (the main trace)  200 GSM8K test questions, seeded sample, Poisson arrivals at --rate req/s,
                            max_tokens=512. Auto-gradable: 'gold' is the number after '####'.
  prefill (lever 1 extra)   long prompts (8 worked GSM8K examples as few-shot context + a question),
                            max_tokens=1, so almost all work is prefill. Not graded.
  decode  (lever 1 extra)   short prompts, max_tokens=512 with ignore_eos, so almost all work is decode. Not graded.

Poisson arrivals: inter-arrival gaps are exponential with mean 1/rate, drawn from a seeded RNG, so the schedule is
identical on every machine and every run.

Usage (repo root, venv active):
    python trace/make_trace.py                                   # -> trace/trace.jsonl  (the frozen main trace)
    python trace/make_trace.py --workload prefill --out trace/prefill.jsonl
    python trace/make_trace.py --workload decode  --out trace/decode.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = None  # no system prompt: Qwen3's chat template default is used
INSTRUCTION = ("Solve the following math problem step by step. "
               "Write the final answer as a single number on the last line, in the form 'Answer: <number>'.")


def poisson_arrivals(n: int, rate: float, seed: int) -> list[float]:
    """n arrival times (seconds from t0) of a Poisson process with `rate` arrivals/s. Deterministic for a seed."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(round(t, 6))
    return out


def gsm8k_gold(solution: str) -> str:
    """Gold answer = text after '####', commas removed (same rule as harness/grading.parse_gold)."""
    return solution.split("####")[-1].strip().replace(",", "")


def load_gsm8k(split: str):
    from datasets import load_dataset  # lazy import: tests of poisson_arrivals() don't need `datasets`
    return load_dataset("openai/gsm8k", "main", split=split)


def build(workload: str, n: int, rate: float, seed: int, max_tokens: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    test = load_gsm8k("test")
    idx = sorted(rng.sample(range(len(test)), n))  # seeded sample of n questions, kept in dataset order
    arrivals = poisson_arrivals(n, rate, seed)
    items = []

    if workload == "gsm8k":
        for k, (i, t) in enumerate(zip(idx, arrivals)):
            row = test[i]
            items.append({"id": f"gsm8k-{i:04d}", "messages": [{"role": "user",
                          "content": f"{INSTRUCTION}\n\n{row['question']}"}],
                          "gold": gsm8k_gold(row["answer"]), "arrival_s": t, "max_tokens": max_tokens,
                          "ignore_eos": False})
    elif workload == "prefill":
        # Few-shot block from the TRAIN split so it never overlaps the test questions. ~8 worked solutions is
        # roughly 1.5-2k tokens, which keeps the whole request inside max_model_len=4096.
        train = load_gsm8k("train")
        for k, (i, t) in enumerate(zip(idx, arrivals)):
            shots = rng.sample(range(len(train)), 8)
            context = "\n\n".join(f"Question: {train[j]['question']}\nSolution: {train[j]['answer']}" for j in shots)
            items.append({"id": f"prefill-{i:04d}", "messages": [{"role": "user", "content":
                          f"{context}\n\nQuestion: {test[i]['question']}\nSolution:"}],
                          "gold": None, "arrival_s": t, "max_tokens": 1, "ignore_eos": False})
        max_tokens = 1
    elif workload == "decode":
        for k, (i, t) in enumerate(zip(idx, arrivals)):
            items.append({"id": f"decode-{i:04d}", "messages": [{"role": "user", "content":
                          f"Explain in great detail, step by step, how to solve: {test[i]['question']}"}],
                          "gold": None, "arrival_s": t, "max_tokens": max_tokens, "ignore_eos": True})
    else:
        raise ValueError(workload)

    meta = {"workload": workload, "n": n, "rate_req_per_s": rate, "seed": seed, "max_tokens": max_tokens,
            "dataset": "openai/gsm8k main test", "expected_duration_s": arrivals[-1],
            "note": "frozen after Phase 1; never regenerate"}
    return items, meta


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workload", default="gsm8k", choices=["gsm8k", "prefill", "decode"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--rate", type=float, default=3.0,
                   help="req/s. 200 req at 3/s ~ 67 s of arrivals (plan: >= 60 s of load per run)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", default=str(Path(__file__).parent / "trace.jsonl"))
    p.add_argument("--force", action="store_true", help="overwrite an existing trace (ONLY before Phase 1 freeze)")
    a = p.parse_args(argv)

    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists. The trace is frozen; pass --force only if Phase 1 is not finished yet.")
    items, meta = build(a.workload, a.n, a.rate, a.seed, a.max_tokens)
    out.write_text("".join(json.dumps(it) + "\n" for it in items))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(items)} requests to {out}; arrivals span {meta['expected_duration_s']:.1f}s")


if __name__ == "__main__":
    main()
