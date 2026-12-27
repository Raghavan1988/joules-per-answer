"""
kernel/check_head_ties.py — PURPOSE
===================================
Why can the Two-Pass Cauchy-Schwarz Filter and the real BF16 head differ at all? (worklog 2026-12-26: 1 token in ~53,900 inside vLLM.) Hypothesis: the
two best tokens are one BF16 step apart and an exact score sits on the rounding boundary, so the ORDER of FP32 additions decides.
Stress test: real hidden states times a few factors (new roundings, same distribution). Every disagreement is re-scored in FP64.
Control: does the BF16 head agree with ITSELF when the same rows arrive in batches of a different size?

    python -m kernel.check_head_ties --cache <file.pt>
"""
from __future__ import annotations

import argparse
import math

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--factors", default="1.0,1.03,0.97,1.07,0.91")
    a = p.parse_args()
    from harness.gpu import gpu_lock
    from kernel.check_head import load_states
    from kernel.head import TwoPassCauchySchwarzFilter

    with gpu_lock(), torch.inference_mode():
        h, w, _ = load_states(a.cache)
        head = TwoPassCauchySchwarzFilter(w)
        real = lambda x: torch.nn.functional.linear(x, w).float().argmax(-1)                     # noqa: E731
        run = lambda f, x, m: torch.cat([f(x[i:i + m]).long().clone() for i in range(0, len(x), m)])   # noqa: E731
        total, ours_real, self_diff, worst, farther = 0, 0, 0, 0.0, 0
        for fac in map(float, a.factors.split(",")):
            x = (h.float() * fac).to(torch.bfloat16)
            t8, t5, o = run(real, x, 8), run(real, x, 5), run(head, x, 8)
            total += len(x)
            self_diff += int((t8 != t5).sum())
            for i in ((o != t8) | (t8 != t5)).nonzero()[:, 0].tolist():
                pair = sorted({int(o[i]), int(t8[i]), int(t5[i])})
                ex = [float((x[i].double() * w[t].double()).sum()) for t in pair]
                step = 2.0 ** (math.floor(math.log2(max(map(abs, ex)))) - 7)
                gap = min(abs(e / step - math.floor(e / step) - 0.5) for e in ex)                # distance to a rounding boundary
                worst = max(worst, gap)
                ours_real += int(o[i] != t8[i])
                farther += int(o[i] != t8[i] and abs(ex[pair.index(int(o[i]))] - max(ex)) > step)
                print(f"x{fac} row {i}: ours {int(o[i])}, BF16 head {int(t8[i])} (M=8) {int(t5[i])} (M=5); exact scores "
                      f"{[f'{e:.5f}' for e in ex]} for {pair}; BF16 step {step}; {gap:.1e} steps from a rounding boundary")
        print(f"\n{total} positions: ours vs BF16 head {ours_real} differ; BF16 head vs itself at another batch size {self_diff} differ")
        print(f"largest distance to a rounding boundary among all differences: {worst:.1e} BF16 steps; "
              f"cases where our token is more than one step below the best: {farther}")


if __name__ == "__main__":
    main()
