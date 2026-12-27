"""
kernel/check_head.py — PURPOSE
==============================
Correctness gate of kernel/head.py (worklog 2026-12-26) on real hidden states: every answer position of the primary questions.
  gate    the token equals the lowest-index argmax of the FP32 scores rounded to BF16, at EVERY position;
  counted separately: differences from the BF16 head as PyTorch computes it (its rounding order can differ at near-ties).
Hidden states come from kernel/head_screen.py and are cached in --cache. Batch sizes 1-16 are cycled so all are exercised.

    python -m kernel.check_head --cache <file.pt>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def load_states(cache: str):
    if not Path(cache).exists():
        from kernel.head_screen import hidden_states

        h, _, w, src = hidden_states()
        torch.save({"h": h.cpu(), "w": w.cpu(), "src": src}, cache)
        torch.cuda.empty_cache()
    d = torch.load(cache)
    return d["h"].cuda(), d["w"].cuda(), d["src"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--block-n", type=int, default=64)
    a = p.parse_args()
    from harness.gpu import gpu_lock
    from kernel.head import SUB, TwoPassCauchySchwarzFilter

    with gpu_lock(), torch.inference_mode():
        h, w, src = load_states(a.cache)
        w32 = w.float()
        head = TwoPassCauchySchwarzFilter(w, block_n=a.block_n)
        print(f"{len(h)} positions from {src}; screen reads {head.bytes_read / 1e9:.3f} GB, BF16 head {w.numel() * 2 / 1e9:.3f} GB")
        i, m, bad, vs_head, ref_check, blocks = 0, 1, [], 0, 0, []
        while i < len(h):
            x = h[i:i + m]
            got = head(x).long().clone()
            blocks.append(head.cnt[:len(x)].sum(1).clone())
            r = (x.float() @ w32.t()).to(torch.bfloat16)
            top = r == r.amax(1, keepdim=True)
            want = torch.where(top, torch.arange(len(w), device="cuda"), len(w)).amin(1)
            bad += [(i + j, len(x), int(got[j]), int(want[j])) for j in (got != want).nonzero()[:, 0].tolist()]
            vs_head += int((torch.nn.functional.linear(x, w).float().argmax(-1) != got).sum())
            ref_check += int((r.float().argmax(-1) != want).sum())
            i, m = i + len(x), m % 16 + 1
        b = torch.cat(blocks).float()
        print(f"mismatches vs exact reference: {len(bad)}   {bad[:5]}")
        print(f"differences from PyTorch's BF16 head + argmax: {vs_head} ({vs_head / len(h):.3%}); of the same scores, argmax tie rule alone: {ref_check}")
        q = torch.quantile(b[:: max(1, len(b) // 50000)], torch.tensor([0.5, 0.9, 0.99, 1.0], device="cuda")).tolist()
        print(f"rescored {SUB}-token blocks per row: mean {b.mean():.1f}, median/p90/p99/max {q}; mean bytes {b.mean() * SUB * 5120 / 1e6:.2f} MB per row")
    print("GATE", "PASS" if not bad else "FAIL")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
