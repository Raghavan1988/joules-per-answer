"""
kernel/analyze_profile.py — PURPOSE
===================================
Runbook Step 6a: turn one Nsight Systems profile (from harness/profile_run.py) into the numbers the kernel proposal
needs. CPU only; reads files, never touches the GPU.

  1. Kernel time by CATEGORY (weight GEMMs, attention, norms, activation, rotary, sampling/logits, other), from
     `kern_cuda_gpu_kern_sum.csv`. These are shares of GPU KERNEL TIME, not of energy (time share != energy share).
  2. A modelled byte budget per decode step for Qwen3-4B (bf16 weights, KV per token), and the implied effective
     bandwidth: modelled weight bytes per step / measured GEMM time per step. Compare it with the measured
     copy-bandwidth peak to see how much headroom the weight path has.

Every modelled number is labelled "modelled"; every measured number names its source file.

Usage:
    python -m kernel.analyze_profile results/raw/profile-stock-<ts> [--peak-gbs <measured copy GB/s>]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

# Ordered: the first matching rule wins. Matched against the lower-cased kernel name.
CATEGORIES = [
    ("attention", r"flash|fwd_kernel|attn|attention|paged|reshape_and_cache|unified_attention"),
    ("norm", r"rms_?norm|layer_?norm|fused_add_rms"),
    ("activation", r"silu|act_and_mul|gelu"),
    ("rotary", r"rotary|rope"),
    ("sampling/logits", r"softmax|argmax|topk|top_k|sampl|logit|gumbel|log_softmax|reduce.*max|cub::"),
    ("weight GEMM", r"gemm|gemv|sm\d+_xmma|cutlass|ampere_|cublas|matmul|splitk|s16816|tensorop|nvjet|_mm_"),
    ("copy/elementwise", r"elementwise|copy|fill|cat|index|scatter|gather|memcpy|vectorized"),
]


def categorize(name: str) -> str:
    n = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, n):
            return cat
    return "other"


def qwen3_4b_bytes(cfg_path: str | None = None) -> dict:
    """Modelled bytes read per decode step (bf16 = 2 bytes), from the model's config.json."""
    if cfg_path is None:
        cfg_path = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/config.json"))[0]
    c = json.load(open(cfg_path))
    h, L, nh, kv, hd, I, V = (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                              c["num_key_value_heads"], c["head_dim"], c["intermediate_size"], c["vocab_size"])
    per_layer = {"qkv_proj": h * (nh + 2 * kv) * hd, "o_proj": nh * hd * h, "gate_up_proj": h * 2 * I,
                 "down_proj": I * h}
    mats = {k: v * L * 2 for k, v in per_layer.items()}
    mats["lm_head"] = V * h * 2
    return {"weight_bytes_by_matrix": mats, "weight_bytes_per_step": sum(mats.values()),
            "kv_bytes_per_token": L * 2 * kv * hd * 2, "layers": L}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw_dir")
    p.add_argument("--peak-gbs", type=float, default=None, help="measured READ bandwidth, GB/s (kernel/bw_peak.py)")
    a = p.parse_args(argv)
    raw = Path(a.raw_dir)
    rows = list(csv.DictReader(open(raw / "kern_cuda_gpu_kern_sum.csv")))
    tot = sum(float(r["Total Time (ns)"]) for r in rows)
    cats: dict[str, dict] = {}
    for r in rows:
        c = categorize(r["Name"])
        d = cats.setdefault(c, {"ns": 0.0, "instances": 0, "kernels": []})
        d["ns"] += float(r["Total Time (ns)"])
        d["instances"] += int(r["Instances"])
        d["kernels"].append((float(r["Total Time (ns)"]), int(r["Instances"]), r["Name"][:110]))

    print(f"GPU kernel time in the profiled window: {tot / 1e9:.2f} s across {len(rows)} kernel names "
          f"(measured, {raw / 'kern_cuda_gpu_kern_sum.csv'})\n")
    print(f"{'category':<18} {'share':>7} {'time s':>8} {'launches':>9}")
    for c, d in sorted(cats.items(), key=lambda kv: -kv[1]["ns"]):
        print(f"{c:<18} {d['ns'] / tot:>7.1%} {d['ns'] / 1e9:>8.2f} {d['instances']:>9}")
    print("\nTop 15 kernels:")
    for t, n, name in sorted((k for d in cats.values() for k in d["kernels"]), reverse=True)[:15]:
        print(f"  {t / tot:6.1%}  {n:>8}x  {t / n / 1e3:8.1f} us avg  [{categorize(name)}] {name}")

    m = qwen3_4b_bytes()
    print(f"\nModelled bf16 weight bytes per decode step: {m['weight_bytes_per_step'] / 1e9:.2f} GB "
          f"({', '.join(f'{k} {v / 1e9:.2f}' for k, v in m['weight_bytes_by_matrix'].items())})")
    prof = [json.loads(l) for l in open(raw.parent.parent / "profile.jsonl") if raw.name in l]
    if prof:
        r = prof[-1]
        print(f"Measured batch in the window (/metrics, {raw / 'running.csv'}): mean running "
              f"{r.get('window_running_mean', float('nan')):.1f}, p10/p50/p90 {r.get('window_running_p10_p50_p90')}, "
              f"max waiting {r.get('window_waiting_max')}; {r.get('window_tokens_per_s', float('nan')):.0f} tok/s")
    gemm = cats.get("weight GEMM")
    if gemm:
        # One decode step launches each weight GEMM once per layer (qkv, o, gate_up, down) + lm_head.
        per_step = 4 * m["layers"] + 1
        steps = gemm["instances"] / per_step
        bw = m["weight_bytes_per_step"] * steps / (gemm["ns"] / 1e9) / 1e9
        # Cross-check the step count with a kernel that runs exactly once per layer per step (KV-cache write).
        kv_writes = sum(n for d in cats.values() for _, n, name in d["kernels"] if "reshape_and_cache" in name)
        if kv_writes:
            print(f"\nCross-check: KV-cache write launches {kv_writes} / {m['layers']} layers = "
                  f"{kv_writes / m['layers']:.0f} forward steps")
        print(f"\nGEMM launches {gemm['instances']} ≈ {steps:.0f} forward steps (assumes {per_step} weight GEMMs/step; "
              f"check against the kernel list). Effective weight bandwidth (modelled bytes / measured GEMM time): "
              f"{bw:.0f} GB/s" + (f" = {bw / a.peak_gbs:.0%} of measured read peak {a.peak_gbs:.0f} GB/s"
                                   if a.peak_gbs else ""))


if __name__ == "__main__":
    main()
