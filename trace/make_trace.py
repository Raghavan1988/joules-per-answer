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


DATASET = "openai/gsm8k"
MODEL = "Qwen/Qwen3-4B"
MAX_MODEL_LEN = 4096          # must match harness/config.py
TOKEN_MARGIN = 16             # safety margin for template/special tokens


def resolve_revision(revision: str | None) -> str:
    """Pin the dataset to an exact commit (review note: an unpinned dataset can change under the same name)."""
    if revision:
        return revision
    from huggingface_hub import HfApi
    return HfApi().dataset_info(DATASET).sha


def load_gsm8k(split: str, revision: str):
    from datasets import load_dataset  # lazy import: tests of poisson_arrivals() don't need `datasets`
    return load_dataset(DATASET, "main", split=split, revision=revision)


def prompt_tokens(tok, messages: list[dict]) -> int:
    """Exact prompt length as vLLM will see it: Qwen3 chat template, generation prompt, thinking off."""
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    # transformers 5 returns a BatchEncoding (dict-like but NOT a dict subclass); older versions return a list of ids.
    # len() of a BatchEncoding counts its keys (2), which is why this checks for "input_ids" explicitly.
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
    n = len(ids)
    if n < 10:   # every real prompt here has instruction text; a tiny count means the length is being misread
        raise RuntimeError(f"implausible prompt length {n} tokens: tokenizer output format changed?")
    return n


def build(workload: str, n: int, rate: float, seed: int, max_tokens: int, revision: str,
          exclude: frozenset = frozenset(), arrival_seed: int | None = None) -> tuple[list[dict], dict]:
    """`exclude`: dataset indices never sampled (held-out sets). `arrival_seed`: defaults to `seed`."""
    if n <= 0 or not (rate > 0) or max_tokens <= 0:
        raise ValueError(f"need n > 0, rate > 0, max_tokens > 0 (got n={n}, rate={rate}, max_tokens={max_tokens})")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(seed)
    test = load_gsm8k("test", revision)
    if n > len(test):
        raise ValueError(f"n={n} exceeds the {len(test)} GSM8K test questions")
    pool = range(len(test)) if not exclude else [i for i in range(len(test)) if i not in exclude]
    if n > len(pool):
        raise ValueError(f"n={n} exceeds the {len(pool)} questions left after excluding {len(exclude)}")
    idx = sorted(rng.sample(pool, n))  # seeded sample of n questions, kept in dataset order
    arrivals = poisson_arrivals(n, rate, seed if arrival_seed is None else arrival_seed)
    items = []

    if workload == "gsm8k":
        for i, t in zip(idx, arrivals):
            row = test[i]
            items.append({"id": f"gsm8k-{i:04d}", "messages": [{"role": "user",
                          "content": f"{INSTRUCTION}\n\n{row['question']}"}],
                          "gold": gsm8k_gold(row["answer"]), "arrival_s": t, "max_tokens": max_tokens,
                          "ignore_eos": False})
    elif workload == "prefill":
        # Few-shot block from the TRAIN split so it never overlaps the test questions. Start with 8 worked solutions
        # and drop shots until the TOKENIZED prompt fits max_model_len (measured, not estimated).
        train = load_gsm8k("train", revision)
        max_tokens = 1
        for i, t in zip(idx, arrivals):
            shots = rng.sample(range(len(train)), 8)
            while True:
                context = "\n\n".join(f"Question: {train[j]['question']}\nSolution: {train[j]['answer']}"
                                      for j in shots)
                msgs = [{"role": "user", "content": f"{context}\n\nQuestion: {test[i]['question']}\nSolution:"}]
                if prompt_tokens(tok, msgs) + max_tokens + TOKEN_MARGIN <= MAX_MODEL_LEN or len(shots) == 1:
                    break
                shots = shots[:-1]
            items.append({"id": f"prefill-{i:04d}", "messages": msgs,
                          "gold": None, "arrival_s": t, "max_tokens": max_tokens, "ignore_eos": False})
    elif workload == "decode":
        for i, t in zip(idx, arrivals):
            items.append({"id": f"decode-{i:04d}", "messages": [{"role": "user", "content":
                          f"Explain in great detail, step by step, how to solve: {test[i]['question']}"}],
                          "gold": None, "arrival_s": t, "max_tokens": max_tokens, "ignore_eos": True})
    else:
        raise ValueError(workload)

    # Every request must fit the frozen context length, measured with the real tokenizer.
    lengths = [prompt_tokens(tok, it["messages"]) for it in items]
    too_long = [it["id"] for it, n_tok in zip(items, lengths) if n_tok + it["max_tokens"] > MAX_MODEL_LEN]
    if too_long:
        raise ValueError(f"{len(too_long)} requests exceed max_model_len={MAX_MODEL_LEN}: {too_long[:5]}")

    meta = {"workload": workload, "n": n, "rate_req_per_s": rate, "seed": seed, "max_tokens": max_tokens,
            "arrival_seed": seed if arrival_seed is None else arrival_seed, "n_excluded": len(exclude),
            "dataset": f"{DATASET} main test", "dataset_revision": revision, "tokenizer": MODEL,
            "prompt_tokens_min": min(lengths), "prompt_tokens_mean": sum(lengths) / len(lengths),
            "prompt_tokens_max": max(lengths), "expected_duration_s": arrivals[-1],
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
    p.add_argument("--revision", default=None, help="GSM8K dataset commit; default = current commit, recorded in meta")
    p.add_argument("--exclude", nargs="*", default=[], help="trace files whose gsm8k questions must not be reused")
    p.add_argument("--arrival-seed", type=int, default=None, help="seed for arrivals only (default: --seed)")
    p.add_argument("--force", action="store_true", help="overwrite an existing trace (ONLY before Phase 1 freeze)")
    a = p.parse_args(argv)

    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists. The trace is frozen; pass --force only if Phase 1 is not finished yet.")
    exclude = frozenset(int(json.loads(line)["id"].split("-")[1]) for f in a.exclude
                        for line in Path(f).read_text().splitlines() if line.strip())
    items, meta = build(a.workload, a.n, a.rate, a.seed, a.max_tokens, resolve_revision(a.revision),
                        exclude=exclude, arrival_seed=a.arrival_seed)
    if a.exclude:
        meta["excluded_from"] = a.exclude
        assert not exclude & {int(it["id"].split("-")[1]) for it in items}, "held-out overlap"
    out.write_text("".join(json.dumps(it) + "\n" for it in items))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(items)} requests to {out}; arrivals span {meta['expected_duration_s']:.1f}s")


if __name__ == "__main__":
    main()
