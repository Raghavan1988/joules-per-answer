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
    ("activation quant", r"abs_amax|scaled_fp8_quant|dynamic_per_token|per_token_quant|static_scaled|quant_kernel|dynamic_scaled"),
    ("attention", r"flash|fwd_kernel|attn|attention|paged|reshape_and_cache|unified_attention"),
    ("norm", r"rms_?norm|layer_?norm|fused_add_rms"),
    ("activation", r"silu|act_and_mul|gelu"),
    ("rotary", r"rotary|rope"),
    ("sampling/logits", r"softmax|argmax|topk|top_k|sampl|logit|gumbel|log_softmax|reduce.*max|cub::"),
    ("weight GEMM", r"marlin|gemm|gemv|sm\d+_xmma|cutlass|ampere_|cublas|matmul|splitk|s16816|tensorop|nvjet|_mm_"),
    ("copy/elementwise", r"elementwise|copy|fill|cat|index|scatter|gather|memcpy|vectorized"),
]


# The Qwen3-4B config.json fields used by the byte model. Used when the model is not in the local HF cache, so the
# committed profiles can be re-analysed on any machine.
QWEN3_4B_CONFIG = {"hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
                   "head_dim": 128, "intermediate_size": 9728, "vocab_size": 151936}


def categorize(name: str) -> str:
    n = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, n):
            return cat
    return "other"


def qwen3_4b_bytes(cfg_path: str | None = None, linear_bytes: float = 2.0) -> dict:
    """
    Modelled weight bytes read per decode step. The model shape comes from `cfg_path`, else the config.json in the
    local HF cache, else QWEN3_4B_CONFIG. `linear_bytes` is bytes per weight of the 4 per-layer linear layers
    (2 = bf16, 1 = FP8, ~0.5 = 4-bit plus scales). lm_head stays bf16 (vLLM does not quantize it). Quantization
    scales are ignored (< 1% for per-channel FP8).
    """
    if cfg_path is None:
        cached = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/config.json"))
        cfg_path = cached[0] if cached else None
    c = json.loads(Path(cfg_path).read_text()) if cfg_path else QWEN3_4B_CONFIG
    h, L, nh, kv, hd, I, V = (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                              c["num_key_value_heads"], c["head_dim"], c["intermediate_size"], c["vocab_size"])
    per_layer = {"qkv_proj": h * (nh + 2 * kv) * hd, "o_proj": nh * hd * h, "gate_up_proj": h * 2 * I,
                 "down_proj": I * h}
    mats = {k: v * L * linear_bytes for k, v in per_layer.items()}
    mats["lm_head"] = V * h * 2
    return {"weight_bytes_by_matrix": mats, "weight_bytes_per_step": sum(mats.values()),
            "kv_bytes_per_token": L * 2 * kv * hd * 2, "layers": L}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw_dir")
    p.add_argument("--linear-bytes", type=float, default=2.0, help="bytes per linear-layer weight: 2 bf16, 1 fp8")
    p.add_argument("--peak-gbs", type=float, default=None, help="measured READ bandwidth, GB/s (kernel/bw_peak.py)")
    a = p.parse_args(argv)
    raw = Path(a.raw_dir)
    rows = list(csv.DictReader(open(raw / "kern_cuda_gpu_kern_sum.csv")))
    tot = sum(float(r["Total Time (ns)"]) for r in rows)
    cats: dict[str, dict] = {}
    for r in rows:
        time_ns, launches = float(r["Total Time (ns)"]), int(r["Instances"])
        stats = cats.setdefault(categorize(r["Name"]), {"ns": 0.0, "instances": 0, "kernels": []})
        stats["ns"] += time_ns
        stats["instances"] += launches
        stats["kernels"].append((time_ns, launches, r["Name"][:110]))

    print(f"GPU kernel time in the profiled window: {tot / 1e9:.2f} s across {len(rows)} kernel names "
          f"(measured, {raw / 'kern_cuda_gpu_kern_sum.csv'})\n")
    print(f"{'category':<18} {'share':>7} {'time s':>8} {'launches':>9}")
    for c, d in sorted(cats.items(), key=lambda kv: -kv[1]["ns"]):
        print(f"{c:<18} {d['ns'] / tot:>7.1%} {d['ns'] / 1e9:>8.2f} {d['instances']:>9}")
    print("\nTop 15 kernels:")
    for t, n, name in sorted((k for d in cats.values() for k in d["kernels"]), reverse=True)[:15]:
        print(f"  {t / tot:6.1%}  {n:>8}x  {t / n / 1e3:8.1f} us avg  [{categorize(name)}] {name}")

    m = qwen3_4b_bytes(linear_bytes=a.linear_bytes)
    print(f"\nModelled weight bytes per decode step ({a.linear_bytes:g} B/weight linear, bf16 lm_head): {m['weight_bytes_per_step'] / 1e9:.2f} GB "
          f"({', '.join(f'{k} {v / 1e9:.2f}' for k, v in m['weight_bytes_by_matrix'].items())})")
    prof = [json.loads(l) for l in open(raw.parent.parent / "profile.jsonl") if raw.name in l]
    if prof:
        r = prof[-1]
        print(f"Measured batch in the window (/metrics, {raw / 'running.csv'}): mean running "
              f"{r.get('window_running_mean', float('nan')):.1f}, p10/p50/p90 {r.get('window_running_p10_p50_p90')}, "
              f"max waiting {r.get('window_waiting_max')}; {r.get('window_tokens_per_s', float('nan')):.0f} tok/s")
    gemm = cats.get("weight GEMM")
    kv_writes = sum(n for d in cats.values() for _, n, name in d["kernels"] if "reshape_and_cache" in name)
    if gemm and kv_writes:
        # Steps from a kernel that runs exactly once per layer per forward step (the KV-cache write). The GEMM launch
        # count is NOT used: kernels per GEMM differ between bf16, FP8 and AWQ paths.
        steps = kv_writes / m["layers"]
        t_step = tot / 1e9 / steps
        g_step = gemm["ns"] / 1e9 / steps
        bw = m["weight_bytes_per_step"] / g_step / 1e9
        print(f"\nForward steps (KV-cache writes / {m['layers']} layers): {steps:.0f}; kernel time per step "
              f"{t_step * 1e3:.2f} ms, of which weight GEMMs {g_step * 1e3:.2f} ms")
        print(f"Effective weight bandwidth (modelled bytes / measured GEMM time per step): {bw:.0f} GB/s"
              + (f" = {bw / a.peak_gbs:.0%} of the measured read peak {a.peak_gbs:.0f} GB/s" if a.peak_gbs else ""))
        big = [(t, n, name) for t, n, name in gemm["kernels"] if t / n > 0.8e6]
        if big:      # at decode only lm_head (0.78 GB bf16) takes > 0.8 ms per launch
            lt = sum(t for t, _, _ in big) / 1e9
            lb = m["weight_bytes_by_matrix"]["lm_head"]
            print(f"lm_head-sized launches (> 0.8 ms each): {sum(n for _, n, _ in big)} launches, {lt / tot * 1e9:.1%} "
                  f"of kernel time, {lb * steps / lt / 1e9:.0f} GB/s")
            rest_b = m["weight_bytes_per_step"] - lb
            rest_t = gemm["ns"] / 1e9 - lt
            print(f"Other (per-layer linear) GEMMs: {rest_t / tot * 1e9:.1%} of kernel time, "
                  f"{rest_b * steps / rest_t / 1e9:.0f} GB/s"
                  + (f" = {rest_b * steps / rest_t / 1e9 / a.peak_gbs:.0%} of peak" if a.peak_gbs else ""))

if __name__ == "__main__":
    main()
