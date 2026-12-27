"""
kernel/check_head_memcheck.py — PURPOSE
=======================================
A short workload for NVIDIA's memory checker (worklog 2026-12-26): every launch of the Two-Pass Cauchy-Schwarz Filter on shapes that stress
its masks. A head whose N is not a whole number of tiles, all batch sizes 1-64, pruned and unpruned, inputs far outside
FP16's range, NaN and infinity; then the same on the real output head if --cache is given.

    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck python -m kernel.check_head_memcheck [--cache <states.pt>]

The checker reports out-of-bounds reads and writes in the kernels; this script only has to run them.

PYTORCH_NO_CUDA_MEMORY_CACHING=1 is part of the test. The checker knows the device allocations, and PyTorch normally cuts tensors
out of large pooled blocks, so a read past one tensor into its neighbour is inside an allocation and is NOT reported. Without the
pool every tensor is its own allocation. `--control` proves the setup: a kernel that reads ONE element past a 1000-element tensor
(4 bytes, same memory page, harmless). The checker must report exactly that read, or a clean result means nothing.
"""
from __future__ import annotations

import argparse
import importlib

import torch

BF = torch.bfloat16


def exercise(head, xs, sizes) -> int:
    calls = 0
    for scale in (1.0, 2.0**-100, 2.0**12, 2.0**100):
        for m in sizes:
            x = (xs[:m].float() * scale).to(BF)
            for prune in (True, False):
                head(x, prune=prune)
                calls += 1
    for val in (float("nan"), float("inf"), float("-inf")):
        for m in (1, sizes[-1]):
            x = xs[:m].clone()
            x[m - 1, 3] = val
            head(x)
            x[m - 1] = val
            head(x)
            calls += 2
    torch.cuda.synchronize()
    return calls


def control() -> None:
    """Positive control: read x[1000] of a 1000-element tensor. The checker must flag it when the memory pool is off."""
    import triton
    import triton.language as tl

    @triton.jit
    def overrun(x_ptr, out_ptr, n):
        i = tl.arange(0, 1024)
        tl.store(out_ptr + i, tl.load(x_ptr + i + 1, mask=i < n, other=0.0), mask=i < n)      # reads x[1] .. x[n]

    x, out = torch.zeros(1000, device="cuda"), torch.zeros(1000, device="cuda")
    overrun[(1,)](x, out, 1000)
    torch.cuda.synchronize()
    print("control finished: one read of 4 bytes, one element past a 4000-byte tensor", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache")
    p.add_argument("--impl", default="kernel.head")
    p.add_argument("--control", action="store_true", help="run only the deliberate one-element overrun")
    a = p.parse_args()
    if a.control:
        return control()
    mod = importlib.import_module(a.impl)
    with torch.inference_mode():
        gen = torch.Generator(device="cuda").manual_seed(0)
        for n, k, block_n in [(1040, 256, 64), (1040, 256, 128), (48, 128, 64)]:
            w = (torch.randn(n, k, device="cuda", generator=gen) * 0.05).to(BF)
            xs = (torch.randn(64, k, device="cuda", generator=gen) * 3).to(BF)
            print(f"N {n} K {k} tile {block_n}: {exercise(mod.TwoPassCauchySchwarzFilter(w, max_m=64, block_n=block_n), xs, list(range(1, 65)))} calls", flush=True)
        if a.cache:
            d = torch.load(a.cache)
            w, xs = d["w"].cuda(), d["h"][:64].cuda()
            print(f"real head {tuple(w.shape)}: {exercise(mod.TwoPassCauchySchwarzFilter(w, max_m=64), xs, [1, 17, 64])} calls", flush=True)
    print("workload finished")


if __name__ == "__main__":
    main()
