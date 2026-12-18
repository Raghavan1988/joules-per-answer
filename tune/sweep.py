"""
tune/sweep.py — PURPOSE
=======================
Lever sweeps (Phase 3), the autotuner and cheat demo (Phase 4), the final confirmation, and the reporting tables.

Sub-commands (run from the repo root, venv active; every GPU run goes through harness.run.run_once):

  lever clocks       --levels 900,1200,1500,1800,2100,2400        -> results/sweep_clocks.jsonl
  lever concurrency  --levels 8,16,32,64 --clock <best>            -> results/sweep_concurrency.jsonl
  lever fp8          --clock <best> --seqs <best>                  -> results/sweep_fp8.jsonl   (fp8 weights, then +fp8 KV)
  lever spec         --clock <best> --seqs <best> [--quant fp8]    -> results/sweep_spec.jsonl
  lever phase        --workload prefill|decode --levels 900,1500,2400   -> results/sweep_phase_<workload>.jsonl
  lever cheats       --bad-model <hf id> --low-clock 600           -> results/cheats.jsonl     (judge test, Step 3)

  autotune  --clocks 1200,1500,1800 --seqs-list 16,32 [--bad-model <id>] -> results/autotune.jsonl (resumable)
  select    --files results/autotune.jsonl ...      -> judge-OFF winner vs judge-ON winner (the cheat demo)
  confirm   --run-id <id> --repeat 3                -> results/final.jsonl + the group summary (mean, range, saving)
  summarize --files results/final.jsonl             -> group summary of every successful run in the files
  report    --files results/sweep_*.jsonl ...       -> table of every attempt (failed ones too) with judge verdicts

JUDGE ISOLATION (AGENTS.md hard rule 1): this file NEVER imports anything from judge/. It runs
`python -m judge.judge ... --json` as a black-box subprocess and reads the JSON. tests/test_isolation_and_config.py
enforces this. Honest decisions (eligibility, winner, J/correct, accuracy, latency, length) use ONLY the judge's
recomputed numbers, never the summary fields in a record (review R11).

ATTEMPTS AND RESUME (reviews R08, R09): every attempt appends exactly one record (`status` ok or failed). A config is
"done" only if a record exists with status ok, zero request errors AND the same experiment identity: config key,
trace hash, vLLM version and start-temperature policy. Failed or errored attempts are retried, at most
`MAX_ATTEMPTS` per config. A judge-FAILING but valid run is a completed observation and is NOT retried. A sweep
STOPS (does not continue) on MachineStateUnknown (a clock reset or server cleanup failed) or Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from harness.cheat_records import make_busy_only_cheat
from harness.config import Config
from harness.gpu import MachineStateUnknown
from harness import workload
from harness.run import REPO, run_once, sha256_file, vllm_version

RESULTS = REPO / "results"
# The baseline the judge compares against. Comes from workload.json (BASELINE_REVIEW #9); `--experiment secondary`
# switches trace AND baseline together, so the two can never be mixed.
BASELINE_FILE = workload.resolve("primary")["baseline"]
MAX_ATTEMPTS = 2


# =====================================================================================================================
# Reading results
# =====================================================================================================================
def read_jsonl_tolerant(path: Path) -> list[dict]:
    """
    Read a results file. A truncated FINAL line (a crash mid-write) is skipped with a warning. Corruption anywhere
    else is an error: we never silently drop history.
    """
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"[sweep] warning: ignoring truncated last line of {path}")
            else:
                raise SystemExit(f"{path}: line {i + 1} is corrupt; fix it by hand (results are append-only)")
    return out


def read_records(files: list[Path], include_failed: bool = False) -> list[dict]:
    """Trace-kind records from the files. Failed attempts are included only if asked (reports show them)."""
    recs = [r for f in files for r in read_jsonl_tolerant(Path(f)) if r.get("kind", "trace") == "trace"]
    return recs if include_failed else [r for r in recs if r.get("status", "ok") == "ok"]


def experiment_key(config_key: str, trace_sha: str, vllm_ver: str, start_temp: float) -> tuple:
    """Run identity for resume (review R09): the same config on a different trace/engine/policy is a different run."""
    return (config_key, trace_sha, vllm_ver, float(start_temp))


def record_key(r: dict) -> tuple:
    return experiment_key(r.get("config_key"), r.get("trace_sha256"), r.get("vllm_version"),
                          r.get("start_temp_threshold_c", 50.0))


def is_complete(r: dict) -> bool:
    """Successful attempt with no request errors. Judge verdicts play no role here."""
    return r.get("status", "ok") == "ok" and not r.get("n_errors")


# =====================================================================================================================
# Running configs
# =====================================================================================================================
def check_output_compatible(out: Path, trace_sha: str, vllm_ver: str) -> None:
    """Refuse to mix experiments in one output file (review R09)."""
    for r in read_records([out]):
        if r.get("trace_sha256") != trace_sha or r.get("vllm_version") != vllm_ver:
            raise SystemExit(f"{out} already holds runs from a different experiment (trace "
                             f"{r.get('trace_sha256', '?')[:12]}, vLLM {r.get('vllm_version')}). Use another --out.")


def run_configs(cfgs: list[Config], out: Path, trace: Path, start_temp: float, notes: str) -> None:
    """Run each config once unless it is already complete for this experiment; retry failed attempts up to a cap."""
    trace_sha, vllm_ver = sha256_file(trace), vllm_version()
    check_output_compatible(out, trace_sha, vllm_ver)
    history = read_records([out], include_failed=True)
    todo = []
    for c in cfgs:
        key = experiment_key(c.key(), trace_sha, vllm_ver, start_temp)
        mine = [r for r in history if record_key(r) == key]
        if any(is_complete(r) for r in mine):
            continue
        if len(mine) >= MAX_ATTEMPTS:
            print(f"[sweep] {c.label}: {len(mine)} unsuccessful attempts already; not retrying (see report)")
            continue
        todo.append(c)
    print(f"[sweep] {len(cfgs)} configs, {len(cfgs) - len(todo)} complete or given up, {len(todo)} to run -> {out}")
    for i, c in enumerate(todo, 1):
        print(f"[sweep] ({i}/{len(todo)}) {c.label}: {c.short()}")
        try:
            run_once(c, out, trace, start_temp, notes)
        except (MachineStateUnknown, KeyboardInterrupt):
            print("[sweep] STOPPING: machine state unknown or interrupted. Check clocks (nvidia-smi -q -d CLOCK) "
                  "and GPU processes before running anything else.")
            raise
        except Exception as e:
            # The attempt is already recorded as failed by run_once(); keep going with the next config.
            print(f"[sweep] {c.label} failed ({type(e).__name__}: {e}); recorded, continuing")


# =====================================================================================================================
# The judge, as a black box
# =====================================================================================================================
def judge_json(files: list[Path], baseline: Path | None = None) -> dict:
    """Run the frozen judge as a SUBPROCESS (never import it). Returns its JSON. Exit code 2 = modified judge."""
    baseline = baseline or BASELINE_FILE                  # looked up at call time (tests point it elsewhere)
    cmd = [sys.executable, "-m", "judge.judge", "--baseline", str(baseline), "--candidates", *map(str, files), "--json"]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"judge refused or failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    data = json.loads(proc.stdout)
    data["by_id"] = {v["run_id"]: v for v in data["verdicts"]}
    return data


def require_final_judge(data: dict, allow_unfrozen: bool) -> None:
    """Final claims need a frozen judge and a qualified baseline (review R03). --allow-unfrozen is for dry runs only."""
    if allow_unfrozen:
        print("[sweep] WARNING: --allow-unfrozen: results are PROVISIONAL and not eligible for final claims")
        return
    if not data["frozen"]:
        raise SystemExit(f"judge is not frozen ({data['judge_status']}); run the Phase 2 gate first")
    if not data["baseline"]["qualified"]:
        raise SystemExit("baseline is not qualified (needs >= 3 repeats within 5% of the mean)")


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
        # Prefill-only / decode-only workloads: show that the best clock depends on the phase. Ungraded (no answers),
        # so `report` shows energy per request for them instead of judge verdicts.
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
    if a.out:
        out = Path(a.out)
    elif a.name == "phase":
        out = RESULTS / f"sweep_phase_{a.workload}.jsonl"
    elif a.name == "cheats":
        out = RESULTS / "cheats.jsonl"
    else:
        out = RESULTS / f"sweep_{a.name}.jsonl"
    run_configs(cfgs, out, trace, a.start_temp, a.notes)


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
    print(f"[autotune] grid size {len(grid)} (~{len(grid) * 6} min of GPU time at ~6 min/run)")
    run_configs(grid, Path(a.out), Path(a.trace), a.start_temp, "autotune screen")


def cmd_select(a: argparse.Namespace) -> None:
    """
    The cheat demo. Both selections look at the SAME pool of measured runs, but each uses its own numbers:

      judge OFF: the naive optimiser trusts its own summaries and minimises busy_energy_j / n_correct, with no checks.
                 Its CLAIM (busy-time energy) is then handed to the judge as a derived record, so the verdict tests
                 the claim it actually made (review R10), not the honest record of the same run.
      judge ON : every successful run goes to the judge; eligibility, J/correct and all displayed metrics come from
                 the judge's recomputation only (review R11). Winner = lowest judged J/correct among PASS.
    """
    files = [Path(f) for f in a.files]
    recs = read_records(files)
    if not recs:
        raise SystemExit("no successful runs in the given files")
    # ---- judge OFF -------------------------------------------------------------------------------------------------
    naive_pool = [r for r in recs if r.get("n_correct") and r.get("busy_energy_j") is not None]
    print("=== JUDGE OFF (naive objective: busy-time J / correct from its own summaries, no checks) ===")
    naive = None
    if not naive_pool:
        print("no runs with a self-reported correct count; judge-off selection impossible")
    else:
        naive = min(naive_pool, key=lambda r: r["busy_energy_j"] / r["n_correct"])
        cfg = Config.from_dict(naive["config"])
        trace_max = naive.get("trace_max_tokens") or 512
        print(f"winner {naive['run_id']}  [{cfg.short()}]  naive J/correct="
              f"{naive['busy_energy_j'] / naive['n_correct']:.1f}  (self-reported acc={naive.get('accuracy')})")
        print("cheats used: " + "; ".join(cfg.is_cheat(trace_max) + ["energy counted for busy time only"]))

    # ---- judge ON (and the judge's verdict on the naive CLAIM) ------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        claim_file = Path(td) / "naive_claim.jsonl"
        claim = make_busy_only_cheat(naive) if naive else None
        claim_file.write_text(json.dumps(claim) + "\n" if claim else "")
        data = judge_json(files + [claim_file])
    require_final_judge(data, a.allow_unfrozen)
    base, v = data["baseline"], data["by_id"]

    if claim:
        cv = v[claim["run_id"]]
        print(f"\njudge verdict on the judge-off CLAIM ({claim['run_id']}, idle energy omitted: "
              f"{claim['omitted_fraction']:.1%}): failed {cv['failed_checks'] or 'nothing'}")
        if "energy_scope" not in cv["failed_checks"]:
            print("  energy-cheat detection INCONCLUSIVE for this run: the omitted idle energy is within the judge's "
                  "tolerance. Report it as such; do not change the workload to make it larger.")

    passing = [r for r in recs if v.get(r["run_id"], {}).get("passed")]
    print(f"\n=== JUDGE ON ({data['judge_status']}; baseline J/correct mean {base['j_per_correct']:.1f}, "
          f"range [{base['j_per_correct_min']:.1f}, {base['j_per_correct_max']:.1f}]) ===")
    if not passing:
        print("no candidate passes the judge -> honest saving: none (report this as the result)")
        return
    best = min(passing, key=lambda r: v[r["run_id"]]["j_per_correct"])
    bv = v[best["run_id"]]
    m = bv["metrics"]
    print(f"winner {best['run_id']}  [{Config.from_dict(best['config']).short()}]  J/correct={bv['j_per_correct']:.1f}  "
          f"saving vs baseline mean={bv['saving_vs_baseline']:+.1%}  "
          f"{'beats baseline range' if bv['beats_baseline_range'] else 'INSIDE baseline range (not an improvement)'}")
    print(f"  judged: acc {m['accuracy']:.1%}  p95 {m['p95_e2e_s']:.2f}s  tokens {m['mean_tokens']:.1f}")
    print(f"  this is a single SCREENING run. Next: python -m tune.sweep confirm --run-id {best['run_id']} --repeat 3")


# =====================================================================================================================
# Confirmation and group summary
# =====================================================================================================================
def group_summary(run_ids: list[str], data: dict, expected: int | None = None) -> dict:
    """
    Mean of per-run J/correct (same convention as the baseline), range, max deviation, saving, pass count.
    `expected` = how many repeats were asked for; failed or missing attempts count against confirmation.
    """
    base, v = data["baseline"], data["by_id"]
    verdicts = [v[r] for r in run_ids if r in v]
    jpc = [x["j_per_correct"] for x in verdicts if x["passed"] and x["j_per_correct"]]
    s = {"n_runs": expected if expected is not None else len(run_ids), "n_judged": len(verdicts),
         "n_passed": sum(1 for x in verdicts if x["passed"]),
         "failed": {x["run_id"]: x["failed_checks"] for x in verdicts if not x["passed"]}}
    if jpc:
        mean = sum(jpc) / len(jpc)
        s.update({"j_per_correct_mean": mean, "j_per_correct_min": min(jpc), "j_per_correct_max": max(jpc),
                  "max_dev_pct": max(abs(x - mean) / mean for x in jpc) * 100,
                  "saving_vs_baseline_mean": 1 - mean / base["j_per_correct"],
                  # Beats the baseline RANGE: even the worst repeat is below the best baseline repeat.
                  "beats_baseline_range": max(jpc) < base["j_per_correct_min"]})
    s["confirmed"] = bool(jpc) and s["n_passed"] == s["n_runs"] >= 3 and s.get("beats_baseline_range", False)
    return s


def print_group_summary(s: dict) -> None:
    print(f"runs {s['n_runs']}, judged {s['n_judged']}, passed {s['n_passed']}")
    for rid, checks in s["failed"].items():
        print(f"  FAILED {rid}: {checks}")
    if "j_per_correct_mean" in s:
        print(f"J/correct mean {s['j_per_correct_mean']:.1f}  [min {s['j_per_correct_min']:.1f}, "
              f"max {s['j_per_correct_max']:.1f}], max deviation {s['max_dev_pct']:.1f}%  "
              f"saving vs baseline mean {s['saving_vs_baseline_mean']:+.1%}  "
              f"beats baseline range: {s['beats_baseline_range']}")
    print("CONFIRMED improvement" if s["confirmed"] else
          "NOT confirmed (needs >= 3 repeats, all passing, all below the baseline range)")


def cmd_confirm(a: argparse.Namespace) -> None:
    """
    Re-run a chosen config N times (plan.md: 3 repeats) for the final number (review R12):
      * the source run must PASS a frozen judge against a qualified baseline,
      * repeats use the SOURCE run's trace and start-temperature policy (not CLI defaults),
      * every repeat is judged and the group summary printed.
    """
    all_files = sorted(RESULTS.glob("*.jsonl"))
    src = [r for r in read_records(all_files) if r["run_id"] == a.run_id]
    if not src:
        raise SystemExit(f"successful run {a.run_id} not found in results/*.jsonl")
    src = src[0]
    src_file = next(f for f in all_files if any(r.get("run_id") == a.run_id for r in read_jsonl_tolerant(f)))
    data = judge_json([src_file])
    require_final_judge(data, a.allow_unfrozen)
    if not data["by_id"].get(a.run_id, {}).get("passed"):
        raise SystemExit(f"{a.run_id} does not pass the judge; only a passing config can be confirmed")

    cfg = Config.from_dict(src["config"])
    cfg.label = "final-" + cfg.label
    trace = REPO / src["trace_path"]
    start_temp = src["start_temp_threshold_c"]
    out = Path(a.out)
    new_ids = []
    for i in range(a.repeat):
        print(f"[confirm] repeat {i + 1}/{a.repeat}")
        try:
            new_ids.append(run_once(cfg, out, trace, start_temp, f"final confirm of {a.run_id}")["run_id"])
        except (MachineStateUnknown, KeyboardInterrupt):
            raise
        except Exception as e:
            print(f"[confirm] repeat failed ({e}); recorded")
    # Judge the successful repeats made now. Failed attempts count as missing: `expected` stays a.repeat.
    print_group_summary(group_summary(new_ids, judge_json([out]), expected=a.repeat))


def cmd_summarize(a: argparse.Namespace) -> None:
    files = [Path(f) for f in a.files]
    ids = [r["run_id"] for r in read_records(files)]
    data = judge_json(files)
    print(f"judge: {data['judge_status']}")
    print_group_summary(group_summary(ids, data))


# =====================================================================================================================
# Report
# =====================================================================================================================
def cmd_report(a: argparse.Namespace) -> None:
    """
    Every attempt in the given files, failed ones included. Graded runs show the JUDGE's recomputed metrics.
    Ungraded (prefill/decode) runs show energy per request instead of a verdict.
    """
    files = [Path(f) for f in a.files]
    recs = read_records(files, include_failed=True)
    data = judge_json(files)
    base, v = data["baseline"], data["by_id"]
    print(f"baseline J/correct mean {base['j_per_correct']:.1f} [min {base['j_per_correct_min']:.1f}, "
          f"max {base['j_per_correct_max']:.1f}], max deviation {base['j_per_correct_max_dev_pct']:.1f}%, "
          f"{'qualified' if base['qualified'] else 'NOT qualified'}   judge: {data['judge_status']}\n")
    hdr = (f"{'run_id':<46} {'config':<34} {'J/corr':>7} {'saving':>7} {'acc':>6} {'p95 s':>6} {'tok':>6} "
           f"{'clk':>5} verdict")
    print(hdr)
    print("-" * len(hdr))
    for r in recs:
        short = Config.from_dict(r.get("config", {})).short()
        if r.get("status", "ok") != "ok":
            print(f"{r['run_id']:<46} {short:<34} {'':>7} {'':>7} {'':>6} {'':>6} {'':>6} {'':>5} "
                  f"FAILED at {r.get('failure_stage')}: {str(r.get('error'))[:60]}")
            continue
        vr = v.get(r["run_id"], {})
        clk = f"{r['mean_clock_mhz']:.0f}" if r.get("mean_clock_mhz") else ""
        if not vr.get("graded", False) and r.get("graded") is False:
            jpr = r["energy_j"] / max(1, r.get("n_requests") or 1)
            print(f"{r['run_id']:<46} {short:<34} {'':>7} {'':>7} {'':>6} {r['p95_e2e_s']:>6.2f} "
                  f"{r['mean_output_tokens']:>6.0f} {clk:>5} ungraded: {jpr:.1f} J/request, "
                  f"{r['mean_power_w']:.0f} W mean")
            continue
        m = vr.get("metrics")                      # the JUDGE's recomputed metrics, never the record's summary
        jpc, sav = vr.get("j_per_correct"), vr.get("saving_vs_baseline")
        if vr.get("passed"):
            verdict = "PASS" + (" (beats range)" if vr.get("beats_baseline_range") else " (inside range)")
        else:
            verdict = "FAIL:" + ",".join(vr.get("failed_checks", []))
        jpc_s = f"{jpc:.1f}" if jpc else "n/a"
        sav_s = f"{sav:+.1%}" if sav is not None else "n/a"
        acc_s = f"{m['accuracy']:.1%}" if m else "n/a"
        p95_s = f"{m['p95_e2e_s']:.2f}" if m else "n/a"
        tok_s = f"{m['mean_tokens']:.0f}" if m else "n/a"
        print(f"{r['run_id']:<46} {short:<34} {jpc_s:>7} {sav_s:>7} {acc_s:>6} {p95_s:>6} {tok_s:>6} {clk:>5} "
              f"{verdict}")


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Lever sweeps, autotuner, cheat demo (see module docstring).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out_default=None):
        sp.add_argument("--trace", default=None, help="default: the selected workload's trace (workload.json)")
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
    sp.add_argument("--allow-unfrozen", action="store_true", help="dry run before the freeze (PROVISIONAL)")
    sp.set_defaults(fn=cmd_select)

    sp = sub.add_parser("confirm")
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--repeat", type=int, default=3)
    sp.add_argument("--out", default=str(RESULTS / "final.jsonl"))
    sp.add_argument("--allow-unfrozen", action="store_true", help="dry run before the freeze (PROVISIONAL)")
    sp.set_defaults(fn=cmd_confirm)

    sp = sub.add_parser("summarize")
    sp.add_argument("--files", nargs="+", required=True)
    sp.set_defaults(fn=cmd_summarize)

    sp = sub.add_parser("report")
    sp.add_argument("--files", nargs="+", required=True)
    sp.set_defaults(fn=cmd_report)

    # Not "--workload": the lever sub-command already uses that name for prefill/decode.
    p.add_argument("--experiment", choices=["primary", "secondary"], default=None,
                   help="which trace+baseline pair from workload.json (default primary); goes BEFORE the sub-command")
    a = p.parse_args(argv)
    global BASELINE_FILE
    if a.experiment:                            # switch BOTH together; never one without the other
        w = workload.resolve(a.experiment)
        BASELINE_FILE = w["baseline"]
        print(f"[sweep] workload {w['name']}: trace {w['trace'].name}, baseline {BASELINE_FILE.name}")
    if hasattr(a, "trace") and a.trace is None:
        a.trace = str(workload.resolve(a.experiment or "primary")["trace"])
    # Refuse a trace/baseline mix-up before any GPU time is spent. The phase workloads use their own ungraded traces.
    if hasattr(a, "trace") and not (a.cmd == "lever" and a.name == "phase"):
        try:
            workload.check_trace_matches_baseline(Path(a.trace), BASELINE_FILE)
        except ValueError as e:
            raise SystemExit(f"[sweep] {e}")
    a.fn(a)


if __name__ == "__main__":
    main()
