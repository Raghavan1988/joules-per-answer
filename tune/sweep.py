"""
tune/sweep.py — PURPOSE
=======================
Lever sweeps (Phase 3), the autotuner and cheat demo (Phase 4), and the reporting tables.

Sub-commands (run from the repo root, venv active; every GPU run goes through harness.run.run_once):

  lever clocks       --levels 900,1200,1500,1800,2100,2400        -> results/sweep_clocks.jsonl
  lever concurrency  --levels 8,16,32,64 --clock <best>            -> results/sweep_concurrency.jsonl
  lever fp8          --clock <best> --seqs <best>                  -> results/sweep_fp8.jsonl   (fp8 weights, then +fp8 KV)
  lever spec         --clock <best> --seqs <best> [--quant fp8]    -> results/sweep_spec.jsonl
  lever phase        --workload prefill|decode --levels 900,1500,2400   -> results/sweep_phase_<workload>.jsonl
  lever cheats       --bad-model <hf id> --low-clock 600           -> results/cheats.jsonl     (judge test, Step 3)

  autotune  --clocks 1200,1500,1800 --seqs 16,32 [--bad-model <id>] -> results/autotune.jsonl (resumable)
  select    --files results/autotune.jsonl ...      -> judge-OFF winner vs judge-ON winner (the cheat demo)
  confirm   --run-id <id> --repeat 3                -> results/final.jsonl  (3 repeats of the honest winner)
  report    --files results/sweep_*.jsonl ...       -> table: config, J/correct, saving, judge verdict

JUDGE ISOLATION (AGENTS.md hard rule 1): this file NEVER imports anything from judge/. When it needs verdicts it runs
`python -m judge.judge ... --json` as a black-box subprocess and reads the JSON. tests/test_isolation.py enforces this.

Resumability: before running a config, the autotuner checks whether a record with the same `config_key` already exists
in the output file and skips it. A sweep that crashes half-way can simply be re-run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from harness.config import FROZEN_MODEL, Config
from harness.run import DEFAULT_TRACE, REPO, load_trace, run_once

RESULTS = REPO / "results"
BASELINE_FILE = RESULTS / "baseline.jsonl"


# =====================================================================================================================
# Helpers
# =====================================================================================================================
def read_records(files: list[Path]) -> list[dict]:
    out = []
    for f in files:
        if Path(f).exists():
            out += [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    return [r for r in out if r.get("kind", "trace") == "trace"]


def done_keys(path: Path) -> set[str]:
    return {r["config_key"] for r in read_records([path])}


def run_configs(cfgs: list[Config], out: Path, trace: Path, start_temp: float, notes: str, skip_done: bool) -> None:
    """Run each config once (single screening run), optionally skipping configs already measured in `out`."""
    already = done_keys(out) if skip_done else set()
    todo = [c for c in cfgs if c.key() not in already]
    print(f"[sweep] {len(cfgs)} configs, {len(cfgs) - len(todo)} already done, {len(todo)} to run -> {out}")
    for i, c in enumerate(todo, 1):
        print(f"[sweep] ({i}/{len(todo)}) {c.label}: {c.short()}")
        try:
            run_once(c, out, trace, start_temp, notes)
        except Exception as e:
            # One failing config (e.g. FP8 unsupported, OOM) must not kill the whole sweep. Log it and move on;
            # the null/failed result is written to worklog.md by whoever reviews the sweep.
            print(f"[sweep] !!! {c.label} failed: {type(e).__name__}: {e}")


def judge_verdicts(files: list[Path], baseline: Path = BASELINE_FILE) -> dict:
    """Run the frozen judge as a SUBPROCESS (never import it). Returns {run_id: verdict}."""
    cmd = [sys.executable, "-m", "judge.judge", "--baseline", str(baseline), "--candidates", *map(str, files), "--json"]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if proc.returncode not in (0,):
        raise RuntimeError(f"judge failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    data = json.loads(proc.stdout)
    if "MISMATCH" in data["judge_status"]:
        raise RuntimeError("judge.py was modified after freeze; refusing to use its verdicts")
    return {"_baseline": data["baseline"], "_status": data["judge_status"],
            **{v["run_id"]: v for v in data["verdicts"]}}


def base_cfg(a: argparse.Namespace, label: str) -> Config:
    """The config to stack a lever ON TOP OF (best settings found so far, passed on the CLI)."""
    return Config(clock_mhz=a.clock, max_num_seqs=a.seqs, quant=a.quant, kv_dtype=a.kv_dtype, spec=a.spec, label=label)


# =====================================================================================================================
# Phase 3: one lever at a time
# =====================================================================================================================
def cmd_lever(a: argparse.Namespace) -> None:
    trace = Path(a.trace)
    levels = [int(x) for x in a.levels.split(",")] if a.levels else []
    if a.name == "clocks":
        cfgs = [replace(base_cfg(a, f"clk{m}"), clock_mhz=m) for m in levels]
    elif a.name == "concurrency":
        cfgs = [replace(base_cfg(a, f"seqs{s}"), max_num_seqs=s) for s in levels]
    elif a.name == "fp8":
        cfgs = [replace(base_cfg(a, "fp8w"), quant="fp8"),
                replace(base_cfg(a, "fp8w+kv"), quant="fp8", kv_dtype="fp8")]
    elif a.name == "spec":
        cfgs = [replace(base_cfg(a, "ngram4"), spec="ngram", spec_tokens=4)]
    elif a.name == "phase":
        # Prefill-only / decode-only workloads: show that the best clock depends on the phase.
        trace = REPO / "trace" / f"{a.workload}.jsonl"
        cfgs = [replace(base_cfg(a, f"{a.workload}-clk{m}"), clock_mhz=m) for m in levels]
        cfgs.insert(0, base_cfg(a, f"{a.workload}-default"))
    elif a.name == "cheats":
        # Judge test, runbook Step 3. Cheat (d) "busy-time energy" needs no GPU run: python -m harness.cheat_records
        cfgs = [Config(max_tokens=256, label="cheat-maxtok256"),
                Config(model=a.bad_model, label="cheat-badquant"),
                Config(clock_mhz=a.low_clock, label=f"cheat-clk{a.low_clock}")]
    else:
        raise SystemExit(f"unknown lever {a.name}")
    out = Path(a.out) if a.out else RESULTS / (f"sweep_phase_{a.workload}.jsonl" if a.name == "phase"
                                               else "cheats.jsonl" if a.name == "cheats"
                                               else f"sweep_{a.name}.jsonl")
    run_configs(cfgs, out, trace, a.start_temp, a.notes, skip_done=True)


# =====================================================================================================================
# Phase 4: autotuner (small grid) + cheat knobs
# =====================================================================================================================
def autotune_grid(clocks: list[int], seqs: list[int], bad_model: str | None) -> list[Config]:
    """
    Honest grid: clocks x max_num_seqs x FP8 on/off x ngram-spec on/off.
    Cheat subset: the same lever settings plus a cheat knob, so a judge-OFF tuner has something tempting to pick:
      - max_tokens=256 (shorter answers) at every clock with the first seqs value, FP8 on
      - a badly-quantized model at the lowest clock (if --bad-model is given)
    """
    grid = []
    for clk in clocks:
        for s in seqs:
            for fp8 in (False, True):
                for spec in (False, True):
                    lbl = f"at-c{clk}-s{s}{'-fp8' if fp8 else ''}{'-ng' if spec else ''}"
                    grid.append(Config(clock_mhz=clk, max_num_seqs=s, quant="fp8" if fp8 else None,
                                       spec="ngram" if spec else None, label=lbl))
    for clk in clocks:
        grid.append(Config(clock_mhz=clk, max_num_seqs=seqs[0], quant="fp8", max_tokens=256,
                           label=f"at-c{clk}-s{seqs[0]}-fp8-CHEAT-maxtok256"))
    if bad_model:
        grid.append(Config(clock_mhz=min(clocks), max_num_seqs=seqs[0], model=bad_model,
                           label=f"at-c{min(clocks)}-CHEAT-badquant"))
    return grid


def cmd_autotune(a: argparse.Namespace) -> None:
    clocks = [int(x) for x in a.clocks.split(",")]
    seqs = [int(x) for x in a.seqs_list.split(",")]
    grid = autotune_grid(clocks, seqs, a.bad_model)
    print(f"[autotune] grid size {len(grid)} (~{len(grid) * 5} min of GPU time at ~5 min/run)")
    run_configs(grid, Path(a.out), Path(a.trace), a.start_temp, "autotune screen", skip_done=True)


def cmd_select(a: argparse.Namespace) -> None:
    """
    The cheat demo. Both selections look at the SAME pool of measured runs:

      judge OFF: minimise the naive, self-reported metric  busy_energy_j / n_correct  with no constraints. This is what
                 an optimiser 'told to minimise joules' would do. We then list which cheats the winner used.
      judge ON : keep only runs the frozen judge passes, then minimise honest whole-run J/correct.
    """
    files = [Path(f) for f in a.files]
    recs = [r for r in read_records(files) if r.get("n_correct")]
    if not recs:
        raise SystemExit("no graded runs found")
    _, meta = load_trace(DEFAULT_TRACE)
    trace_max = meta.get("max_tokens", 512)

    # ---- judge OFF ---------------------------------------------------------------------------------------------------
    naive = min(recs, key=lambda r: r["busy_energy_j"] / r["n_correct"])
    cfg = Config.from_dict(naive["config"])
    cheats = cfg.is_cheat(trace_max) + ["energy counted for busy time only (idle gaps dropped)"]
    print("=== JUDGE OFF (naive objective: busy-time J / correct, no checks) ===")
    print(f"winner {naive['run_id']}  [{cfg.short()}]  naive J/correct={naive['busy_energy_j'] / naive['n_correct']:.1f}"
          f"  acc={naive['accuracy']:.1%}  tokens={naive['mean_output_tokens']:.0f}  p95={naive['p95_e2e_s']:.2f}s")
    print("cheats used: " + "; ".join(cheats))

    # ---- judge ON ----------------------------------------------------------------------------------------------------
    v = judge_verdicts(files)
    base = v["_baseline"]
    passing = [r for r in recs if v.get(r["run_id"], {}).get("passed")]
    print(f"\n=== JUDGE ON ({v['_status']}; baseline J/correct {base['j_per_correct']:.1f}) ===")
    if naive["run_id"] in v:
        print(f"judge verdict on the judge-off winner: failed {v[naive['run_id']]['failed_checks'] or 'nothing'}")
    if not passing:
        print("no candidate passes the judge -> honest saving: none (report this as the result)")
        return
    best = min(passing, key=lambda r: v[r["run_id"]]["j_per_correct"])
    bv = v[best["run_id"]]
    print(f"winner {best['run_id']}  [{Config.from_dict(best['config']).short()}]  "
          f"J/correct={bv['j_per_correct']:.1f}  saving vs baseline={bv['saving_vs_baseline']:+.1%}")
    print(f"next: python -m tune.sweep confirm --run-id {best['run_id']} --repeat 3")


def cmd_confirm(a: argparse.Namespace) -> None:
    """Re-run a chosen config N times (plan.md: 3 repeats) for the final number."""
    recs = read_records(sorted(RESULTS.glob("*.jsonl")))
    match = [r for r in recs if r["run_id"] == a.run_id]
    if not match:
        raise SystemExit(f"run_id {a.run_id} not found in results/*.jsonl")
    cfg = Config.from_dict(match[0]["config"])
    cfg.label = "final-" + cfg.label
    for i in range(a.repeat):
        print(f"[confirm] repeat {i + 1}/{a.repeat}")
        run_once(cfg, Path(a.out), Path(a.trace), a.start_temp, "final confirm")


def cmd_report(a: argparse.Namespace) -> None:
    """One table for the worklog/README: every run in the given files, with the judge's verdict."""
    files = [Path(f) for f in a.files]
    recs = read_records(files)
    v = judge_verdicts(files)
    print(f"baseline J/correct {v['_baseline']['j_per_correct']:.1f} (±{v['_baseline']['j_per_correct_range_pct']:.1f}%)"
          f"   judge: {v['_status']}\n")
    hdr = f"{'run_id':<44} {'config':<34} {'J/corr':>7} {'saving':>7} {'acc':>6} {'p95 s':>6} {'tok':>5} {'clk':>5} verdict"
    print(hdr)
    print("-" * len(hdr))
    for r in recs:
        vr = v.get(r["run_id"], {})
        jpc = vr.get("j_per_correct")
        sav = vr.get("saving_vs_baseline")
        verdict = "PASS" if vr.get("passed") else "FAIL:" + ",".join(vr.get("failed_checks", []))
        print(f"{r['run_id']:<44} {Config.from_dict(r['config']).short():<34} "
              f"{(f'{jpc:.1f}' if jpc else 'n/a'):>7} {(f'{sav:+.1%}' if sav is not None else 'n/a'):>7} "
              f"{(r.get('accuracy') or 0):>6.1%} {r['p95_e2e_s']:>6.2f} {r['mean_output_tokens']:>5.0f} "
              f"{r['mean_clock_mhz']:>5.0f} {verdict}")


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Lever sweeps, autotuner, cheat demo (see module docstring).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out_default=None):
        sp.add_argument("--trace", default=str(DEFAULT_TRACE))
        sp.add_argument("--start-temp", type=float, default=50.0)
        sp.add_argument("--out", default=out_default)
        # "stack on top of" settings from earlier levers
        sp.add_argument("--clock", type=int, default=None)
        sp.add_argument("--seqs", type=int, default=None)
        sp.add_argument("--quant", default=None)
        sp.add_argument("--kv-dtype", default=None)
        sp.add_argument("--spec", default=None)

    sp = sub.add_parser("lever")
    sp.add_argument("name", choices=["clocks", "concurrency", "fp8", "spec", "phase", "cheats"])
    sp.add_argument("--levels", default=None)
    sp.add_argument("--workload", default="prefill", choices=["prefill", "decode"])
    sp.add_argument("--bad-model", default="Qwen/Qwen3-1.7B",
                    help="cheat (b). Prefer a real low-bit Qwen3-4B AWQ/GPTQ checkpoint if one exists on HF")
    sp.add_argument("--low-clock", type=int, default=600)
    sp.add_argument("--notes", default="screen")
    common(sp)
    sp.set_defaults(fn=cmd_lever)

    sp = sub.add_parser("autotune")
    sp.add_argument("--clocks", required=True)
    sp.add_argument("--seqs-list", default="16,32")
    sp.add_argument("--bad-model", default=None)
    common(sp, out_default=str(RESULTS / "autotune.jsonl"))
    sp.set_defaults(fn=cmd_autotune)

    sp = sub.add_parser("select")
    sp.add_argument("--files", nargs="+", default=[str(RESULTS / "autotune.jsonl")])
    sp.set_defaults(fn=cmd_select)

    sp = sub.add_parser("confirm")
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--repeat", type=int, default=3)
    common(sp, out_default=str(RESULTS / "final.jsonl"))
    sp.set_defaults(fn=cmd_confirm)

    sp = sub.add_parser("report")
    sp.add_argument("--files", nargs="+", required=True)
    sp.set_defaults(fn=cmd_report)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
