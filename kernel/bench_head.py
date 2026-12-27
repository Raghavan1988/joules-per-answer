"""
kernel/bench_head.py — PURPOSE
==============================
Time and energy of the Two-Pass Cauchy-Schwarz Filter (kernel/head.py) at a locked clock, against (plan and rule: worklog 2026-12-26):
  bf16         the head config B runs today: BF16 matmul, logits to FP32, argmax
  marlin-fp8   vLLM's Marlin FP8 GEMM on the head + argmax    (NOT guaranteed to give the same token)
  marlin-int4  vLLM's Marlin int4 GEMM, group 128, + argmax   (NOT guaranteed to give the same token)
  two-pass-cauchy-schwarz    kernel/head.py: the same token as the BF16 head
Method as kernel/bench_fp16.py: alternating blocks, uncounted load pre-roll, time and energy from the same window, `bf16-b` as noise
control. Inputs are REAL hidden states (cached by kernel/check_head.py), 50 different batches per graph, because the Two-Pass Cauchy-Schwarz Filter's
work depends on the data. Weights are 0.2-0.8 GB, far larger than the 64 MiB L2, so they always come from DRAM.

    python -m kernel.bench_head probe  --cache <file.pt>      timing only: tile sizes, time per stage, token agreement
    python -m kernel.bench_head run    --cache <file.pt> [--block-n 64]
    python -m kernel.bench_head report --run-id <id>          (CPU only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

from kernel.bench_fp16 import order, report

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "head_bench.jsonl"
IMPLS = ("bf16", "two-pass-cauchy-schwarz", "marlin-fp8", "marlin-int4")
BATCHES = 50


def build(w, block_n: int, chunk: int):
    """impl name -> function(x) returning token ids."""
    import torch
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types

    from kernel.check_w8a16 import marlin_gemm, marlin_layer
    from kernel.head import TwoPassCauchySchwarzFilter

    n, k = w.shape
    head = TwoPassCauchySchwarzFilter(w, block_n=block_n, chunk=chunk)
    s = w.float().abs().max() / 448.0
    fp8 = marlin_layer((w.float() / s).to(torch.float8_e4m3fn), s[None], [n])
    _, q4, s4 = marlin_quantize(w.t().contiguous(), scalar_types.uint4b8, 128)
    zp = torch.empty(0, dtype=torch.int, device="cuda")
    ws = torch.zeros(n * 4, dtype=torch.int, device="cuda")
    return head, {
        "bf16": lambda x: torch.nn.functional.linear(x, w).float().argmax(-1),
        "two-pass-cauchy-schwarz": head,
        "marlin-fp8": lambda x: marlin_gemm(fp8, x).float().argmax(-1),
        "marlin-int4": lambda x: apply_gptq_marlin_linear(x, q4, s4, zp, ws, scalar_types.uint4b8, n, k).float().argmax(-1)}


def batches(h, m: int):
    """BATCHES random rows-sets of real hidden states, fixed seed, the same for every implementation."""
    import torch

    g = torch.Generator().manual_seed(m)
    return [h[torch.randperm(len(h), generator=g)[:m].cuda()].contiguous() for _ in range(BATCHES)]


def probe(a) -> None:
    import torch

    from harness.energy import Nvml
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks
    from kernel.bench_w8a16 import graph_of
    from kernel.check_head import load_states

    nvml = Nvml()
    with gpu_lock():
        assert_gpu_idle(nvml)
        check_machine_state(nvml, "before")
        with locked_clocks(a.clock), torch.inference_mode():
            h, w, _ = load_states(a.cache)

            def us(fn, iters=5):
                g = graph_of(fn, BATCHES)
                ts = []
                for _ in range(iters):
                    b, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    b.record(); g.replay(); e.record(); e.synchronize()                                   # noqa: E702
                    ts.append(b.elapsed_time(e) * 1e3 / BATCHES)
                return sorted(ts)[len(ts) // 2]

            for bn, chunk in ((64, 32), (128, 32), (64, 64), (128, 64)):
                head, fns = build(w, bn, chunk)
                xs = batches(h, 8)
                print(f"two-pass block_n {bn} chunk {chunk}: {us(lambda i: head(xs[i])):.0f} us")
            truth = [fns["bf16"](x) for x in xs]
            for name, fn in fns.items():
                same = sum(int((fn(x) == t).sum()) for x, t in zip(xs, truth))
                print(f"{name:<12} {us(lambda i: fn(xs[i])):7.0f} us   same token as bf16: {same}/{8 * BATCHES}")


def run(a) -> None:
    cache = tempfile.mkdtemp(prefix="triton-head-")
    os.environ["TRITON_CACHE_DIR"] = cache
    import torch

    from harness.energy import Nvml, Sampler, coverage, integrate_power, write_samples_csv
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks
    from harness.run import git_sha, vllm_version
    from kernel.bench_w8a16 import graph_of
    from kernel.check_head import load_states

    nvml = Nvml()
    run_id = f"headbench-{datetime.now():%Y%m%d-%H%M%S}"
    raw = REPO / "results" / "raw" / run_id
    raw.mkdir(parents=True)
    with gpu_lock(), torch.inference_mode():
        assert_gpu_idle(nvml)
        state = check_machine_state(nvml, "before")
        with locked_clocks(a.clock):
            h, w, src = load_states(a.cache)
            head, fns = build(w, a.block_n, a.chunk)
            fns["bf16-b"] = fns["bf16"]
            common = {"run_id": run_id, "kind": "head_bench", "git_sha": git_sha(), "vllm_version": vllm_version(), "gpu_name": nvml.name,
                      "power_source": nvml.power_source, "machine_state": state, "clock_mhz": a.clock, "k": w.shape[1], "n": w.shape[0],
                      "block_n": a.block_n, "chunk": a.chunk, "preroll_s": a.preroll, "hidden_states_from": src}
            first = True
            for m, impls, rounds in [(8, (*IMPLS, "bf16-b"), a.rounds)] + [(m, IMPLS, a.rounds_other) for m in (1, 4, 10)]:
                xs = batches(h, m)
                graphs = {i: graph_of(lambda j, f=fns[i]: f(xs[j]), BATCHES) for i in impls}

                def drive(g, seconds):
                    calls, t0 = 0, time.monotonic()
                    while time.monotonic() - t0 < seconds:
                        for _ in range(2):
                            g.replay()
                        calls += 2 * BATCHES
                        torch.cuda.synchronize()
                    return calls, t0, time.monotonic()

                if first:
                    drive(graphs["bf16"], a.warmup)
                    first = False
                for rnd in range(rounds):
                    for pos, impl in enumerate(order(impls, rnd)):
                        check_machine_state(nvml, "during")
                        sampler = Sampler(nvml)
                        sampler.start()
                        drive(graphs[impl], a.preroll)
                        calls, t0, t1 = drive(graphs[impl], a.seconds)
                        time.sleep(0.15)
                        samples = sampler.stop()
                        check_machine_state(nvml, "during")
                        e = integrate_power(samples, t0, t1)
                        win = [s for s in samples if t0 <= s.t <= t1]
                        path = raw / f"m{m}-r{rnd}-{pos}-{impl}.csv"
                        write_samples_csv(path, samples)
                        rec = {**common, "timestamp": datetime.now().isoformat(timespec="seconds"), "m": m, "round": rnd, "position": pos,
                               "impl": impl, "window_t0": t0, "window_t1": t1, "calls": calls, "energy_j": e, "mean_power_w": e / (t1 - t0),
                               "us_per_call": (t1 - t0) / calls * 1e6, "uj_per_call": e / calls * 1e6, "coverage": coverage(samples, t0, t1),
                               "mean_clock_mhz": mean(s.clock_mhz for s in win), "min_temp_c": min(s.temp_c for s in win),
                               "max_temp_c": max(s.temp_c for s in win), "samples_path": str(path.relative_to(REPO))}
                        with open(OUT, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"M={m:<2} r{rnd} {impl:<12} {rec['us_per_call']:7.1f} us {rec['mean_power_w']:6.1f} W "
                              f"{rec['uj_per_call'] / 1e3:8.2f} mJ  {rec['mean_clock_mhz']:.0f} MHz {rec['max_temp_c']} C", flush=True)
                del graphs
        check_machine_state(nvml, "after")
    sums = {}
    for f in Path(cache).glob("*/*.cubin"):
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        sums[f"{f.stem}-{sha[:12]}.cubin"] = sha
        shutil.copy(f, raw / f"{f.stem}-{sha[:12]}.cubin")
    (raw / "binaries.json").write_text(json.dumps(sums, indent=1) + "\n")
    shutil.rmtree(cache)
    report(run_id, OUT, "bf16")
    report(run_id, OUT, "marlin-fp8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("probe", "run", "report"))
    p.add_argument("--cache")
    p.add_argument("--run-id")
    p.add_argument("--clock", type=int, default=660)
    p.add_argument("--block-n", type=int, default=64)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--preroll", type=float, default=3.0)
    p.add_argument("--warmup", type=float, default=20.0)
    p.add_argument("--rounds", type=int, default=3, help="rounds at M = 8")
    p.add_argument("--rounds-other", type=int, default=2, help="rounds at M = 1, 4, 10")
    a = p.parse_args()
    if a.cmd == "report":
        for base in ("bf16", "marlin-fp8"):
            report(a.run_id, OUT, base)
    else:
        {"probe": probe, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
