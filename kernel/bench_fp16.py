"""
kernel/bench_fp16.py — PURPOSE
==============================
Energy of the FP16 weight path (kernel/w8a16_fp16.py) against the current tensor-core kernel and Marlin, gate_up only, at a
locked clock. Plan, prediction and rule: worklog 2026-12-26.

Unlike bench_w8a16.py, implementations ALTERNATE: each round runs every implementation once, in an order that rotates and
reverses between rounds, so slow drift (temperature, desktop) hits all of them alike. Each block is a load pre-roll that is not
counted, then a measured window; time, power and energy per call all come from that same window. Marlin appears twice per round
(`marlin`, `marlin-b`): the gap between the two is the noise a real difference has to beat. Differences are paired by round.

One JSON line per block -> results/fp16_bench.jsonl; samples and the exact compiled binaries -> results/raw/<run_id>/.

    python -m kernel.bench_fp16 run
    python -m kernel.bench_fp16 report --run-id <id>        (CPU only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "fp16_bench.jsonl"
FULL = ("marlin", "current", "t1", "fp16", "fp16-inline", "marlin-b")
SHAPE = "gate_up"


def order(impls, rnd: int) -> list[str]:
    """Rotate by round and reverse every other round, so no implementation always follows the same neighbour."""
    r = rnd % len(impls)
    o = list(impls[r:]) + list(impls[:r])
    return o[::-1] if rnd % 2 else o


def run(a) -> None:
    cache = tempfile.mkdtemp(prefix="triton-fp16-")
    os.environ["TRITON_CACHE_DIR"] = cache                     # fresh, so the archived binaries are the ones that ran
    import torch

    from harness.energy import Nvml, Sampler, coverage, integrate_power, write_samples_csv
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks
    from harness.run import git_sha, vllm_version
    from kernel.bench_w8a16 import FUSED, REPS, graph_of, n_copies
    from kernel.check_fp16 import tuned
    from kernel.check_w8a16 import DISCOVERY, make_weights, marlin_gemm, marlin_layer
    from kernel.w8a16 import expand_scale, w8a16_gemm
    from kernel.w8a16_fp16 import w8a16_fmt_gemm

    nvml = Nvml()
    run_id = f"fp16bench-{datetime.now():%Y%m%d-%H%M%S}"
    raw = REPO / "results" / "raw" / run_id
    raw.mkdir(parents=True)
    k, n = DISCOVERY[SHAPE]
    with gpu_lock():
        assert_gpu_idle(nvml)
        common = {"run_id": run_id, "kind": "fp16_bench", "git_sha": git_sha(), "vllm_version": vllm_version(),
                  "gpu_name": nvml.name, "power_source": nvml.power_source, "machine_state": check_machine_state(nvml, "before"),
                  "clock_mhz": a.clock, "shape": SHAPE, "k": k, "n": n, "preroll_s": a.preroll}
        with locked_clocks(a.clock):
            torch.manual_seed(0)
            w, sc, widths = make_weights(k, n, FUSED[SHAPE])
            scale = expand_scale(sc, n, widths)
            c = n_copies(n, k)
            ws = [w] + [w.clone() for _ in range(c - 1)]
            mls = [marlin_layer(v, sc, widths) for v in ws]
            plan = [(8, FULL, a.rounds)] + [(m, ("marlin", "current", "fp16", "fp16-inline"), a.rounds_other) for m in (1, 4, 10)]
            first = True
            for m, impls, rounds in plan:
                lp = tuned(SHAPE, m, n, k)
                x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

                def fn(impl):
                    if impl.startswith("marlin"):
                        return lambda i: marlin_gemm(mls[i % c], x)
                    if impl == "current":
                        return lambda i: w8a16_gemm(x, ws[i % c], scale, launch=lp, out=out)
                    return lambda i: w8a16_fmt_gemm(x, ws[i % c], scale, launch=lp, variant=impl, out=out)

                graphs = {i: graph_of(fn(i)) for i in impls}

                def drive(g, seconds):
                    calls, t0 = 0, time.monotonic()
                    while time.monotonic() - t0 < seconds:
                        for _ in range(10):
                            g.replay()
                        calls += 10 * REPS
                        torch.cuda.synchronize()
                    return calls, t0, time.monotonic()

                if first:
                    drive(graphs["marlin"], a.warmup)           # reach a steady temperature before the first block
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
                        rec = {**common, "timestamp": datetime.now().isoformat(timespec="seconds"), "m": m, "round": rnd,
                               "position": pos, "impl": impl, "launch": None if impl.startswith("marlin") else lp.__dict__,
                               "window_t0": t0, "window_t1": t1, "calls": calls, "energy_j": e, "mean_power_w": e / (t1 - t0),
                               "us_per_call": (t1 - t0) / calls * 1e6, "uj_per_call": e / calls * 1e6,
                               "coverage": coverage(samples, t0, t1), "mean_clock_mhz": mean(s.clock_mhz for s in win),
                               "min_temp_c": min(s.temp_c for s in win), "max_temp_c": max(s.temp_c for s in win),
                               "samples_path": str(path.relative_to(REPO))}
                        with open(OUT, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"M={m:<2} r{rnd} {impl:<12} {rec['us_per_call']:7.1f} us {rec['mean_power_w']:6.1f} W "
                              f"{rec['uj_per_call']:9.1f} uJ  {rec['mean_clock_mhz']:.0f} MHz {rec['max_temp_c']} C", flush=True)
        check_machine_state(nvml, "after")
    sums = {}
    for f in Path(cache).glob("*/*.cubin"):
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        shutil.copy(f, raw / f"{f.stem}-{sha[:12]}.cubin")
        sums[f"{f.stem}-{sha[:12]}.cubin"] = sha
    (raw / "binaries.json").write_text(json.dumps(sums, indent=1) + "\n")
    shutil.rmtree(cache)
    report(run_id)


def pct(log100: float) -> float:
    return (math.exp(log100 / 100) - 1) * 100


def report(run_id: str, out: Path = OUT, base: str = "marlin") -> None:
    rows = [r for r in map(json.loads, out.read_text().splitlines()) if r["run_id"] == run_id]
    gaps: dict[str, list[float]] = {}
    print(f"\n{run_id}\n{'M':>2} {'impl':<12} {'us':>7} {'W':>6} {'uJ/call':>9}   vs {base} (paired by round: mean, range)")
    for m in dict.fromkeys(r["m"] for r in rows):
        cell = {(r["round"], r["impl"]): r for r in rows if r["m"] == m}
        impls, rounds = dict.fromkeys(i for _, i in cell), sorted({r for r, _ in cell})
        for i in impls:
            rs = [cell[r, i] for r in rounds]
            d = [math.log(cell[r, i]["uj_per_call"] / cell[r, base]["uj_per_call"]) * 100 for r in rounds]
            gaps.setdefault(i, []).append(mean(d))
            sd = f" sd {stdev(d):.2f}" if len(d) > 1 else ""
            print(f"{m:>2} {i:<12} {mean(r['us_per_call'] for r in rs):7.1f} {mean(r['mean_power_w'] for r in rs):6.1f} "
                  f"{mean(r['uj_per_call'] for r in rs):9.1f}   {pct(mean(d)):+6.2f}%  [{pct(min(d)):+.2f}, {pct(max(d)):+.2f}]{sd}")
    print("\nMean over M (log-ratio, equal weights), implementations measured at every M:")
    for i, g in gaps.items():
        if len(g) == len({r["m"] for r in rows}) and i != base:
            print(f"   {i:<12} {pct(mean(g)):+.2f}% vs {base}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--clock", type=int, default=660)
    r.add_argument("--seconds", type=float, default=10.0)
    r.add_argument("--preroll", type=float, default=3.0)
    r.add_argument("--warmup", type=float, default=20.0)
    r.add_argument("--rounds", type=int, default=4, help="rounds at M = 8, the primary comparison")
    r.add_argument("--rounds-other", type=int, default=2, help="rounds at M = 1, 4, 10")
    q = sub.add_parser("report")
    q.add_argument("--run-id", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else report(a.run_id)


if __name__ == "__main__":
    main()
