"""
kernel/check_w8a16.py — PURPOSE
===============================
Step 6c, PROPOSAL §9.1: numerical correctness of the Triton W8A16 GEMM (kernel/w8a16.py) on the GPU.

For each shape and M, the same FP8 weights and bf16 activations go through:
  * reference: fp32 maths on the dequantized weights (x.float() @ (W.float() * scale).T);
  * vLLM's Marlin W8A16 kernel (config B's GEMM), via vLLM's own weight-preparation code;
  * the Triton kernel, both paths: tensor cores (tc, M padded to 16) and CUDA cores (cc, no padding).
Error = max |y - ref| / max |ref|. PASS if the Triton error <= Marlin's error + 1e-3 (tolerance fixed in PROPOSAL §9.1).
Shapes: the 4 Qwen3-4B linears (discovery) at M = 1..16, plus edge cases. Held-out shapes (kernel/HELDOUT.md H3) are run
only with --heldout. Writes no results file; it is a pass/fail gate. Needs a GPU; never run during a measurement.

    python -m kernel.check_w8a16 [--heldout]
"""
from __future__ import annotations

import argparse
import sys

import torch

from kernel.w8a16 import expand_scale, plan_launch, w8a16_gemm

DISCOVERY = {"qkv": (2560, 6144), "o": (4096, 2560), "gate_up": (2560, 19456), "down": (9728, 2560)}  # (K, N)
EDGE = {"odd_k": (1000, 2560), "tiny": (64, 48), "k_not_block": (2600, 512)}
HELDOUT_LM_HEAD = {"lm_head_like": (2560, 151936)}
TOL = 1e-3


def make_weights(k: int, n: int, logical_widths=None, seed: int = 0):
    """Random bf16 weights quantized to FP8 e4m3 with one scale per logical shard (as vLLM's online FP8 does)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_bf16 = (torch.randn(n, k, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    widths = logical_widths or [n]
    q, scales, start = [], [], 0
    for wd in widths:
        part = w_bf16[start:start + wd].float()
        s = part.abs().max() / 448.0
        q.append((part / s).to(torch.float8_e4m3fn))
        scales.append(s)
        start += wd
    return torch.cat(q), torch.stack(scales), widths


def marlin_layer(w_q: torch.Tensor, shard_scales: torch.Tensor, widths: list[int]):
    """A minimal layer object prepared by vLLM's own Marlin FP8 code path (same as config B)."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_fp8_layer_for_marlin

    n, k = w_q.shape
    layer = torch.nn.Module()
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    layer.orig_dtype = torch.bfloat16
    layer.logical_widths = widths
    layer.weight = torch.nn.Parameter(w_q.t().contiguous(), requires_grad=False)          # (K, N), size_k_first
    layer.weight_scale = torch.nn.Parameter(shard_scales.float(), requires_grad=False)
    prepare_fp8_layer_for_marlin(layer, size_k_first=True)
    return layer


def marlin_gemm(layer, x: torch.Tensor) -> torch.Tensor:
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import apply_fp8_marlin_linear

    return apply_fp8_marlin_linear(x, layer.weight, layer.weight_scale, None,
                                   layer.output_size_per_partition, layer.input_size_per_partition, None)


def rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


def check(name: str, k: int, n: int, ms, widths=None) -> bool:
    w_q, shard_scales, widths = make_weights(k, n, widths)
    scale = expand_scale(shard_scales, n, widths)
    w_deq = w_q.float() * scale[:, None]
    ml = marlin_layer(w_q, shard_scales, widths)
    ok_all = True
    for m in ms:
        x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
        ref = x.float() @ w_deq.t()
        e_marlin = rel_err(marlin_gemm(ml, x), ref)
        e_tc = rel_err(w8a16_gemm(x, w_q, scale), ref)
        e_cc = rel_err(w8a16_gemm(x, w_q, scale, launch=plan_launch(m, n, k, path="cc", block_n=32, block_k=64,
                                                                    split_k=2)), ref)
        ok = max(e_tc, e_cc) <= e_marlin + TOL and torch.isfinite(torch.tensor([e_tc, e_cc])).all()
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:<13} K={k:<6} N={n:<7} M={m:<3} tc {e_tc:.2e}  cc {e_cc:.2e}  "
              f"marlin {e_marlin:.2e}")
    return ok_all


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--heldout", action="store_true", help="also run held-out shapes (H3: M 11-16 + lm_head-like)")
    a = p.parse_args(argv)
    torch.manual_seed(0)
    ms = list(range(1, 11)) + ([] if not a.heldout else list(range(11, 17)))
    ok = True
    fused = {"qkv": [4096, 1024, 1024], "gate_up": [9728, 9728]}       # vLLM keeps one scale per merged shard
    for name, (k, n) in DISCOVERY.items():
        ok &= check(name, k, n, ms, fused.get(name))
    for name, (k, n) in EDGE.items():
        ok &= check(name, k, n, [1, 7, 10])
    if a.heldout:
        for name, (k, n) in HELDOUT_LM_HEAD.items():
            ok &= check(name, k, n, list(range(1, 17)))
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
