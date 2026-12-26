"""
kernel/check_fp16.py — PURPOSE
==============================
Gate 1 of the FP16 experiment (worklog 2026-12-26): correctness of kernel/w8a16_fp16.py with the EXACT tuned launches.
  1. all 256 FP8 byte patterns through the kernel itself (one weight at a time against x = 1): exact, NaN stays NaN;
  2. the four discovery shapes at M = 1..10, every variant and the current kernel, eager and CUDA-graph replay;
  3. real gate_up activations saved by kernel/act_range.py; 4. cancellation; 5. K and N that do not fill the last block.
PASS for 2-5: error <= Marlin's + 1e-3 (PROPOSAL §9.1, unchanged). Held-out shapes are not run.

    python -m kernel.check_fp16 --acts <dir>/gate_up_inputs.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from kernel.check_w8a16 import DISCOVERY, TOL, make_weights, marlin_gemm, marlin_layer, rel_err
from kernel.w8a16 import expand_scale, plan_launch, w8a16_gemm
from kernel.w8a16_fp16 import VARIANTS, w8a16_fmt_gemm

FUSED = {"qkv": [4096, 1024, 1024], "gate_up": [9728, 9728]}


def tuned(name, m, n, k):
    t = json.loads(Path(__file__).with_name("tuned_energy.json").read_text())["tc"][name]
    return plan_launch(m, n, k, **{f: t[f] for f in ("path", "block_n", "block_k", "split_k", "num_warps")})


def all_bytes() -> bool:
    k = 128
    w = torch.zeros(256, k, dtype=torch.uint8, device="cuda")
    w[torch.arange(256), torch.arange(256) % k] = torch.arange(256, dtype=torch.uint8, device="cuda")
    w = w.view(torch.float8_e4m3fn)
    want = w.float().nansum(1)
    want[[0x7F, 0xFF]] = float("nan")
    ok = True
    for v in VARIANTS:
        y = w8a16_fmt_gemm(torch.ones(1, k, dtype=torch.bfloat16, device="cuda"), w, torch.ones(256, device="cuda"),
                           launch=plan_launch(1, 256, k, block_n=64, block_k=128, split_k=1), variant=v)[0].float()
        good = torch.equal(y.nan_to_num(12345.0), want.nan_to_num(12345.0))
        ok &= good
        print("PASS" if good else "FAIL", f"256 FP8 byte patterns, {v}")
    return ok


def case(tag, x, w, sc, widths, lp, graph=False) -> bool:
    n = w.shape[0]
    scale = expand_scale(sc, n, widths)
    ref = x.float() @ (w.float() * scale[:, None]).t()
    e_m = rel_err(marlin_gemm(marlin_layer(w, sc, widths), x), ref)
    errs = {"current": rel_err(w8a16_gemm(x, w, scale, launch=lp), ref)}
    for v in VARIANTS:
        y = w8a16_fmt_gemm(x, w, scale, launch=lp, variant=v)
        errs[v] = rel_err(y, ref)
        if graph:
            from kernel.bench_w8a16 import graph_of

            out = torch.zeros_like(y)
            ws = torch.empty(lp.split_k * x.shape[0] * n, device="cuda")
            g = graph_of(lambda i: w8a16_fmt_gemm(x, w, scale, launch=lp, variant=v, out=out, workspace=ws), reps=2)
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            if not torch.equal(out, y):
                errs[v + "/graph"] = float("inf")
    ok = all(e <= e_m + TOL for e in errs.values())
    print("PASS" if ok else "FAIL", f"{tag:<22} marlin {e_m:.2e}  " + "  ".join(f"{a} {b:.2e}" for a, b in errs.items()))
    return ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True)
    a = p.parse_args()
    from harness.gpu import gpu_lock

    torch.manual_seed(0)
    with gpu_lock():
        ok = all_bytes()
        for name, (k, n) in DISCOVERY.items():
            w, sc, widths = make_weights(k, n, FUSED.get(name))
            if name == "gate_up":
                sc = sc * torch.tensor([1.0, 0.31], device="cuda")            # clearly different gate / up scales
            for m in range(1, 11):
                x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
                ok &= case(f"{name} M={m}", x, w, sc, widths, tuned(name, m, n, k), graph=m in (1, 8))
            if name == "gate_up":
                for layer, act in torch.load(a.acts).items():
                    for m in (1, 8, 10):
                        ok &= case(f"real acts L{layer} M={m}", act[:m].cuda(), w, sc, widths, tuned(name, m, n, k))
                w2 = w.clone()
                b = w2.view(torch.uint8)
                b[:, 1::2] = b[:, ::2] ^ 0x80                                  # negated pairs: near-total cancellation
                x = torch.randn(8, k, device="cuda").to(torch.bfloat16)
                x[:, 1::2] = x[:, ::2]
                x[:, 0] += 0.25
                ok &= case("cancellation M=8", x, w2, sc, widths, tuned(name, 8, n, k))
        for k, n in ((2600, 528), (1000, 2560)):
            w, sc, widths = make_weights(k, n)
            x = (torch.randn(7, k, device="cuda") * 0.5).to(torch.bfloat16)
            for sk in (1, 2):
                ok &= case(f"edge K={k} N={n} s{sk}", x, w, sc, widths, plan_launch(7, n, k, block_n=64, block_k=128, split_k=sk))
    print("GATE 1", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
