"""
kernel/bench_w8a16.py — PURPOSE
===============================
Step 6c, PROPOSAL §8 predictions 1–3 and §9.2: an isolated time, bandwidth and ENERGY microbenchmark of the Triton
W8A16 GEMM against vLLM's Marlin FP8 GEMM (config B's kernel), at locked graphics clocks.

  tune   (discovery shapes only, one clock): sweep block_n / block_k / split_k per shape at M = 8 and write the
         fastest launch to kernel/tuned.json. Timing only.
  bench  for each clock x shape x M x {triton, marlin}:
           * time: a CUDA graph holding REPS calls is replayed, timed with CUDA events -> us per call, GB/s and
             % of the measured read peak (561.3 GB/s, kernel/bw_peak.py) for the weight bytes (N*K);
           * energy: the same graph replayed back to back for --seconds while the 10 Hz sampler runs ->
             mean power and microjoules per call (whole loop window, idle share included, like the main metric).
         One JSON line per measurement -> results/kernel_bench.jsonl; power samples -> results/raw/<run_id>/.

Same safety rules as harness/run.py: the GPU lock, an idle GPU, the machine state (AC, CPU profile, power limit),
the start temperature, and clocks ALWAYS reset afterwards. Never run while another GPU job is running.

    python -m kernel.bench_w8a16 tune  --clock 660
    python -m kernel.bench_w8a16 tune-energy --clock 660           (2026-12-20 energy-first iteration)
    python -m kernel.bench_w8a16 bench --clocks 660,500 --energy-tuned
    python -m kernel.bench_w8a16 bench --clocks 1800,1200,900,660,500 [--ms 1,4,8,10] [--heldout]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TUNED = Path(__file__).with_name("tuned.json")
OUT = REPO / "results" / "kernel_bench.jsonl"
PEAK_GBS = 561.3                    # measured read peak, worklog 2026-12-10 (kernel/bw_peak.py)
REPS = 50                           # GEMM calls captured per CUDA graph
# The RTX 4090 Laptop has a 64 MiB L2 and one weight matrix is 10-48 MiB, so calling the same GEMM back to back reads
# it from L2 (first tune 2026-12-20: 640 GB/s, above the 561 GB/s DRAM peak). Serving reads 4.4 GB of weights per
# step, always from DRAM. So every call rotates through enough weight COPIES to exceed L2 several times over.
COLD_BYTES = 4 * 64 * 2**20

from kernel.check_w8a16 import DISCOVERY, HELDOUT_LM_HEAD, make_weights, marlin_gemm, marlin_layer  # noqa: E402
from kernel.w8a16 import Launch, expand_scale, plan_launch, w8a16_gemm  # noqa: E402

FUSED = {"qkv": [4096, 1024, 1024], "gate_up": [9728, 9728]}


def n_copies(n: int, k: int) -> int:
    """Weight copies needed so a rotation through them reads >= COLD_BYTES (cold, from DRAM)."""
    return max(2, -(-COLD_BYTES // (n * k)))


def graph_of(fn, reps: int = REPS):
    """Capture `reps` calls fn(0), fn(1), ... in one CUDA graph (as vLLM serves decode). Returns the graph."""
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(3):
            fn(i)                                 # warm-up / Triton compile outside the capture
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    return g


def time_graph(g, iters: int = 20) -> float:
    """Microseconds per GEMM call (median of `iters` replays)."""
    import torch

    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1e3 / REPS)
    times.sort()
    return times[len(times) // 2]


def energy_loop(g, nvml, seconds: float):
    """Replay g back to back for `seconds` under the 10 Hz sampler. Returns (calls, t0, t1, samples)."""
    import torch

    from harness.energy import Sampler

    sampler = Sampler(nvml)
    sampler.start()
    time.sleep(0.5)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    calls = 0
    while time.monotonic() - t0 < seconds:
        for _ in range(10):
            g.replay()
        calls += 10 * REPS
        torch.cuda.synchronize()
    t1 = time.monotonic()
    time.sleep(0.3)
    samples = sampler.stop()
    return calls, t0, t1, samples


def load_tuned() -> dict:
    return json.loads(TUNED.read_text()) if TUNED.exists() else {}


def launch_for(name: str, m: int, n: int, k: int, tuned: dict) -> Launch:
    t = tuned.get(name)
    if t:
        return plan_launch(m, n, k, block_n=t["block_n"], block_k=t["block_k"], split_k=t.get("split_k"))
    return plan_launch(m, n, k)


# =====================================================================================================================
def cmd_tune(a) -> None:
    import torch

    from harness.energy import Nvml
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks

    nvml = Nvml()
    results = {}
    with gpu_lock():
        assert_gpu_idle(nvml)
        check_machine_state(nvml, "before")
        with locked_clocks(a.clock):
            for name, (k, n) in DISCOVERY.items():
                w_q, sc, widths = make_weights(k, n, FUSED.get(name))
                scale = expand_scale(sc, n, widths)
                ws_q = [w_q] + [w_q.clone() for _ in range(n_copies(n, k) - 1)]
                x = torch.randn(a.m, k, device="cuda").to(torch.bfloat16)
                out = torch.empty(a.m, n, dtype=torch.bfloat16, device="cuda")
                best = None
                for bn in (16, 32, 64, 128):
                    for bk in (64, 128, 256, 512):
                        for sk in (1, 2, 4, 8, 16, 32):
                            try:
                                lp = plan_launch(a.m, n, k, block_n=bn, block_k=bk, split_k=sk)
                            except ValueError:
                                continue
                            ws = torch.empty(max(1, lp.split_k * a.m * n), dtype=torch.float32, device="cuda")
                            try:
                                g = graph_of(lambda i: w8a16_gemm(x, ws_q[i % len(ws_q)], scale, launch=lp,
                                                                  out=out, workspace=ws))
                                us = time_graph(g, iters=7)
                            except Exception as e:           # e.g. out of shared memory for a large tile
                                print(f"  skip bn={bn} bk={bk} sk={sk}: {type(e).__name__}")
                                continue
                            if best is None or us < best[0]:
                                best = (us, bn, bk, lp.split_k)
                us, bn, bk, sk = best
                if n * k / us / 1e3 > PEAK_GBS:
                    raise SystemExit(f"{name}: {n * k / us / 1e3:.0f} GB/s is above the DRAM peak: cache effect, fix first")
                results[name] = {"block_n": bn, "block_k": bk, "split_k": sk, "us_at_tune": round(us, 2),
                                 "weight_copies": len(ws_q),
                                 "gbs_at_tune": round(n * k / us / 1e3, 1)}
                print(f"[tune] {name}: {results[name]}")
    results["_meta"] = {"clock_mhz": a.clock, "m": a.m, "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "note": "tuned on discovery shapes only (kernel/HELDOUT.md)"}
    TUNED.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[tune] wrote {TUNED}")


TUNED_ENERGY = Path(__file__).with_name("tuned_energy.json")


def candidates(path: str):
    """Energy-tuning search space (2026-12-20 iteration). tc: tensor cores, M padded to 16; cc: CUDA cores, no padding."""
    if path == "tc":
        for bn in (16, 32, 64, 128):
            for bk in (64, 128, 256):
                for sk in (1, 2, 4, 8):
                    yield {"path": "tc", "block_n": bn, "block_k": bk, "split_k": sk, "num_warps": 4}
    else:
        for bn in (16, 32, 64):
            for bk in (32, 64, 128):
                for sk in (1, 2, 4, 8):
                    for nw in (2, 4):
                        yield {"path": "cc", "block_n": bn, "block_k": bk, "split_k": sk, "num_warps": nw}


def tune_settings(a) -> dict:
    return {"clock_mhz": a.clock, "seconds": a.seconds, "start_temp_c": a.start_temp}


def load_partial(path: Path, a) -> dict:
    """Finished picks of an interrupted tune-energy run. Refuses picks made under other settings."""
    if not path.exists():
        raise SystemExit(f"--resume: {path} does not exist")
    results = json.loads(path.read_text())
    if results.get("_settings") != tune_settings(a):
        raise SystemExit(f"--resume: {path.name} was made with {results.get('_settings')}, not {tune_settings(a)}")
    return results


def cmd_tune_energy(a) -> None:
    """Pick, per shape and path, the launch with the lowest MEASURED energy per call (discovery shapes only)."""
    import torch

    from harness.energy import Nvml, integrate_power
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks, wait_for_temp

    nvml = Nvml()
    tune_m = {"tc": 8, "cc": 4}
    partial = TUNED_ENERGY.with_suffix(".partial.json")
    results = load_partial(partial, a) if a.resume else {"tc": {}, "cc": {}}
    with gpu_lock():
        assert_gpu_idle(nvml)
        check_machine_state(nvml, "before")
        with locked_clocks(a.clock):
            for name, (k, n) in DISCOVERY.items():
                w_q, sc, widths = make_weights(k, n, FUSED.get(name))
                scale = expand_scale(sc, n, widths)
                ws_q = [w_q] + [w_q.clone() for _ in range(n_copies(n, k) - 1)]
                for path, m in tune_m.items():
                    if results[path].get(name):
                        print(f"[tune-energy] {name} {path}: kept from {partial.name}", flush=True)
                        continue
                    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                    best = None
                    for cand in candidates(path):
                        try:
                            lp = plan_launch(m, n, k, **cand)
                        except ValueError:
                            continue
                        ws = torch.empty(max(1, lp.split_k * m * n), dtype=torch.float32, device="cuda")
                        try:
                            g = graph_of(lambda i: w8a16_gemm(x, ws_q[i % len(ws_q)], scale, launch=lp, out=out,
                                                              workspace=ws))
                        except Exception as e:
                            print(f"  skip {cand}: {type(e).__name__}")
                            continue
                        print(f"  {datetime.now():%H:%M:%S} {name} {path} {cand}", flush=True)  # names the culprit if a launch faults
                        check_machine_state(nvml, "during")    # 2026-12-20: an unplug mid-tune went unnoticed
                        wait_for_temp(nvml, a.start_temp)
                        us = time_graph(g, iters=5)
                        calls, t0, t1, samples = energy_loop(g, nvml, a.seconds)
                        check_machine_state(nvml, "during")
                        uj = integrate_power(samples, t0, t1) / calls * 1e6
                        if n * k / us / 1e3 > PEAK_GBS:
                            raise SystemExit(f"{name}: above the DRAM peak, cache effect")
                        if best is None or uj < best["uj_at_tune"]:
                            best = {**cand, "uj_at_tune": round(uj, 1), "us_at_tune": round(us, 2), "m": m}
                    results[path][name] = best
                    print(f"[tune-energy] {name} {path}: {best}", flush=True)
                    results["_settings"] = tune_settings(a)
                    partial.write_text(json.dumps(results, indent=2) + "\n")
    results["_meta"] = {"clock_mhz": a.clock, "seconds": a.seconds, "objective": "energy per call",
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "note": "tuned on discovery shapes only (kernel/HELDOUT.md)"}
    TUNED_ENERGY.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[tune-energy] wrote {TUNED_ENERGY}")


def cmd_bench(a) -> None:
    import torch

    from harness.energy import Nvml, coverage, integrate_power, write_samples_csv
    from harness.gpu import assert_gpu_idle, check_machine_state, gpu_lock, locked_clocks, wait_for_temp
    from harness.run import git_sha, vllm_version

    nvml = Nvml()
    tuned = load_tuned()
    shapes = dict(DISCOVERY)
    if a.heldout:
        shapes.update(HELDOUT_LM_HEAD)
    ms = [int(x) for x in a.ms.split(",")] + ([12, 16] if a.heldout else [])
    if not a.heldout and max(ms) > 10:
        raise SystemExit("M > 10 is held-out (kernel/HELDOUT.md H3): pass --heldout")
    run_id = f"kernelbench-{datetime.now():%Y%m%d-%H%M%S}"
    raw = REPO / "results" / "raw" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    common = {"run_id": run_id, "kind": "kernel_bench", "git_sha": git_sha(), "vllm_version": vllm_version(),
              "gpu_name": nvml.name, "power_source": nvml.power_source, "peak_gbs": PEAK_GBS, "reps": REPS,
              "tuned": tuned, "heldout": a.heldout}
    with gpu_lock():
        assert_gpu_idle(nvml)
        common["machine_state"] = check_machine_state(nvml, "before")
        for clk in [int(c) for c in a.clocks.split(",")]:
            with locked_clocks(clk):
                for name, (k, n) in shapes.items():
                    w_q, sc, widths = make_weights(k, n, FUSED.get(name))
                    scale = expand_scale(sc, n, widths)
                    copies = n_copies(n, k)
                    ws_q = [w_q] + [w_q.clone() for _ in range(copies - 1)]
                    mls = [marlin_layer(w, sc, widths) for w in ws_q]
                    for m in ms:
                        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                        if a.energy_tuned:
                            te = json.loads(TUNED_ENERGY.read_text())
                            launches = {f"triton-{p}": plan_launch(m, n, k, **{kk: v for kk, v in te[p][name].items()
                                                                              if kk in ("path", "block_n", "block_k",
                                                                                        "split_k", "num_warps")})
                                        for p in ("tc", "cc")}
                        else:
                            launches = {"triton": launch_for(name, m, n, k, tuned)}
                        need = max(lp.split_k for lp in launches.values()) * m * n
                        ws = torch.empty(max(1, need), dtype=torch.float32, device="cuda")
                        impls = {"marlin": lambda i: marlin_gemm(mls[i % copies], x)}
                        for key, lp_ in launches.items():
                            impls[key] = (lambda lp_: lambda i: w8a16_gemm(x, ws_q[i % copies], scale, launch=lp_,
                                                                          out=out, workspace=ws))(lp_)
                        for impl, fn in impls.items():
                            g = graph_of(fn)
                            check_machine_state(nvml, "during")
                            start_temp = wait_for_temp(nvml, a.start_temp)
                            us = time_graph(g)
                            calls, t0, t1, samples = energy_loop(g, nvml, a.seconds)
                            check_machine_state(nvml, "during")
                            e = integrate_power(samples, t0, t1)
                            tag = f"c{clk}-{name}-m{m}-{impl}"
                            write_samples_csv(raw / f"{tag}.csv", samples)
                            win = [s for s in samples if t0 <= s.t <= t1]
                            rec = {**common, "timestamp": datetime.now().isoformat(timespec="seconds"),
                                   "clock_mhz": clk, "shape": name, "k": k, "n": n, "m": m, "impl": impl,
                                   "weight_copies": copies, "cold_bytes": copies * n * k,
                                   "launch": launches[impl].__dict__ if impl in launches else None,
                                   "energy_tuned": a.energy_tuned,
                                   "us_per_call": us, "gbs": n * k / us / 1e3,
                                   "pct_peak": n * k / us / 1e3 / PEAK_GBS,
                                   "above_dram_peak": n * k / us / 1e3 > PEAK_GBS,
                                   "loop_s": t1 - t0, "calls": calls, "energy_j": e,
                                   "mean_power_w": e / (t1 - t0), "uj_per_call": e / calls * 1e6,
                                   "coverage": coverage(samples, t0, t1),
                                   "mean_clock_mhz": sum(s.clock_mhz for s in win) / max(1, len(win)),
                                   "max_temp_c": max((s.temp_c for s in win), default=None),
                                   "start_temp_c": start_temp, "samples_path": str((raw / f"{tag}.csv").relative_to(REPO))}
                            with open(OUT, "a") as f:
                                f.write(json.dumps(rec) + "\n")
                            print(f"[bench] {tag:<32} {us:8.1f} us  {rec['gbs']:6.0f} GB/s ({rec['pct_peak']:.0%})  "
                                  f"{rec['mean_power_w']:5.1f} W  {rec['uj_per_call']:8.1f} uJ/call  clk {rec['mean_clock_mhz']:.0f}")
        check_machine_state(nvml, "after")
    print(f"[bench] done -> {OUT}  ({run_id})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--clock", type=int, default=660)
    t.add_argument("--m", type=int, default=8)
    b = sub.add_parser("bench")
    b.add_argument("--clocks", default="1800,1200,900,660,500")
    b.add_argument("--ms", default="1,4,8,10", help="discovery M (1-10); --heldout adds 12 and 16")
    b.add_argument("--seconds", type=float, default=5.0)
    b.add_argument("--start-temp", type=float, default=50.0)
    b.add_argument("--heldout", action="store_true")
    b.add_argument("--energy-tuned", action="store_true", help="bench marlin vs triton-tc/-cc from tuned_energy.json")
    e = sub.add_parser("tune-energy")
    e.add_argument("--clock", type=int, default=660)
    e.add_argument("--seconds", type=float, default=2.0)
    e.add_argument("--start-temp", type=float, default=50.0)
    e.add_argument("--resume", action="store_true", help="keep finished picks from tuned_energy.partial.json")
    a = p.parse_args(argv)
    {"tune": cmd_tune, "bench": cmd_bench, "tune-energy": cmd_tune_energy}[a.cmd](a)


if __name__ == "__main__":
    main()
