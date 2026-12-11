"""
kernel/bw_peak.py — PURPOSE
===========================
Measure this GPU's achievable DRAM bandwidth, as the reference for "how close is a kernel to the memory roofline".
The spec sheet number (~576 GB/s for the RTX 4090 Laptop) is a theoretical peak; real kernels reach less.

Two measurements, each on 1 GiB buffers (far larger than the 64 MB L2, so every byte comes from DRAM):
  read      torch.sum over a bf16 tensor        bytes = size
  copy      dst.copy_(src)                      bytes = 2 x size (read + write)
Best of 20 timed iterations after 5 warm-ups, timed with CUDA events. Holds the project GPU lock (one GPU job at a
time) and refuses to run if another process is on the GPU. Default clocks (it resets them first and after).

Usage: python -m kernel.bw_peak    -> prints JSON and appends it to results/profile.jsonl (kind "bandwidth")
"""
from __future__ import annotations

import datetime as dt
import json

import torch

from harness import gpu
from harness.energy import Nvml
from harness.run import REPO


def _best_gbs(fn, nbytes: int, iters: int = 20) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / 1e3)
    return nbytes / best / 1e9


def main() -> None:
    n = 1 << 29                                         # 2^29 bf16 elements = 1 GiB
    with gpu.gpu_lock():
        nvml = Nvml(0)
        gpu.check_machine_state(nvml, "before")
        gpu.assert_gpu_idle(nvml)
        with gpu.locked_clocks(None):
            src = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            dst = torch.empty_like(src)
            read = _best_gbs(lambda: src.sum(dtype=torch.float32), src.numel() * 2)
            copy = _best_gbs(lambda: dst.copy_(src), src.numel() * 2 * 2)
            del src, dst
            torch.cuda.empty_cache()
    rec = {"kind": "bandwidth", "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
           "gpu_name": nvml.name, "buffer_gib": 1, "read_gbs": round(read, 1), "copy_gbs": round(copy, 1),
           "method": "best of 20 after 5 warm-ups, CUDA events, default clocks"}
    print(json.dumps(rec))
    with open(REPO / "results" / "profile.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
