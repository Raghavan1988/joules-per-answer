"""CPU-only audit of the December report. Run python -m review.audit from the repo root."""
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from harness.grading import is_correct
from kernel.w8a16 import plan_launch


def records(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def cadence(group):
    # Count observed changes. Equal adjacent values could also be genuinely equal.
    gaps, rates = [], []
    for r in group:
        with open(r["samples_path"]) as f:
            rows = list(csv.DictReader(f))
        changes = [float(b["t"]) for a, b in zip(rows, rows[1:])
                   if a["power_w"] != b["power_w"]]
        gaps.extend(b - a for a, b in zip(changes, changes[1:]))
        rates.append(len(changes) / (float(rows[-1]["t"]) - float(rows[0]["t"])))
    print(f"Full CSV median change gap {median(gaps):.3f} s, mean changes/s {mean(rates):.2f}")


def serving():
    a = records("results/baseline_r1.5.jsonl")
    b = [r for r in records("results/b_repeats.jsonl")
         if r["config"]["clock_mhz"] == 650 and "marlin" in r["config"]["extra_args"]]
    gold = {q["id"]: q["gold"] for q in records(a[0]["trace_path"])}
    for label, group in (("A", a), ("B", b)):
        print(label, [r["run_id"] for r in group])
        outputs = [{o["id"]: o for o in records(r["outputs_path"])} for r in group]
        assert all(o.keys() == gold.keys() for o in outputs)
        for k in ("energy_j", "j_per_correct", "mean_power_w", "wall_s", "p95_e2e_s"):
            print(k, round(mean(r[k] for r in group), 4))
        print("Questions with varying text", sum(len({o[i]["text"] for o in outputs}) > 1 for i in gold))
        print("Questions with varying correctness", sum(
            len({not o[i]["error"] and is_correct(o[i]["text"], gold[i]) for o in outputs}) > 1 for i in gold))
        cadence(group)
    for k in ("energy_j", "j_per_correct", "p95_e2e_s"):
        print(f"{k} change {mean(r[k] for r in b)/mean(r[k] for r in a)-1:+.2%}")


def bench():
    rows = records("results/kernel_bench.jsonl")
    for r in rows:
        assert abs(r["energy_j"] * 1e6 / r["calls"] - r["uj_per_call"]) < 1e-6
    print(len(rows), "benchmark rows, min coverage", min(r["coverage"] for r in rows))
    rows = [r for r in rows if r["run_id"] == "kernelbench-20261225-223359"]
    cadence(rows)
    impls = ("marlin", "triton-tc", "triton-cc")
    shapes = ("qkv", "o", "gate_up", "down")
    cells = {(r["shape"], r["m"], r["impl"]): r for r in rows}
    assert len(cells) == len(rows) == 48
    for metric in ("uj_per_call", "us_per_call"):
        values = {}
        for shape in shapes:
            values[shape] = [mean(cells[shape, m, i][metric] for m in (1, 4, 8, 10)) for i in impls]
        values["sum"] = list(map(sum, zip(*values.values())))
        for shape, (base, tc, cc) in values.items():
            print(metric, shape, f"{base:.2f} {tc:.2f} {cc:.2f} TC {tc/base-1:+.2%} CC {cc/base-1:+.2%}")
        if metric == "uj_per_call":
            delta = {s: tc - base for s, (base, tc, _) in values.items()}
            print(f"gate_up fraction of excess {delta['gate_up']/delta['sum']:.2%}")
            print(f"o-only model {delta['o']/values['sum'][0]:+.2%}")
        for m in (1, 4, 8, 10):
            base, tc = [sum(cells[s, m, i][metric] for s in shapes) for i in impls[:2]]
            print(metric, m, f"{tc/base-1:+.2%}")
    # Proxy only. The CSV starts ~0.5 s before load. This interior slice
    # avoids the edges. Loop-average call rate is the only available rate.
    for start in (1.5, 2.5, 3.5):
        proxy = Counter()
        for r in rows:
            with open(r["samples_path"]) as f:
                samples = list(csv.DictReader(f))
            watts = mean(float(s["power_w"]) for s in samples
                         if start <= float(s["t"]) - float(samples[0]["t"]) < 5.0)
            proxy[r["impl"]] += watts * r["loop_s"] / r["calls"]
        print(f"Interior proxy [{start},5) s TC {proxy['triton-tc']/proxy['marlin']-1:+.2%}")
    matches = Counter()
    for r in rows:
        if r["launch"]:
            kw = {} if r["impl"] == "triton-tc" else dict(path="cc", block_n=32, block_k=64, split_k=2)
            lp = plan_launch(r["m"], r["n"], r["k"], **kw)
            matches[r["impl"]] += int(vars(lp) == r["launch"])
    print("Exact launch matches to current check_w8a16 per 16 cells", dict(matches))


def graphs():
    profile = next(r for r in records("results/profile.jsonl")
                   if r.get("run_id") == "profile-marlin-clk650-20261219-222109")
    db = Path(profile["kern_sum_csv"]).with_name("profile.sqlite")
    if not db.exists():
        print("Local Nsight SQLite export absent. See review/graphs.csv for saved aggregates.")
        return
    # In this profile a cache write runs once per layer. For graph replays its
    # gridX agrees with the RMSNorm grid and the logged capture-size ladder.
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        rows = con.execute("""
          SELECT graphId, CASE WHEN value LIKE '%reshape_and_cache%' THEN 'cache'
              WHEN value LIKE 'void marlin::Marlin%' THEN 'linear'
              WHEN value LIKE '%flash_fwd_splitkv_combine%' THEN 'combine'
              WHEN value LIKE '%flash_fwd_splitkv_kernel%' THEN 'attention'
              WHEN value LIKE '%direct_copy_kernel_cuda%' THEN 'copy'
              ELSE 'rest' END AS op, min(gridX), max(gridX), count(*), sum(end-start)
          FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName=id
          GROUP BY graphId,op""")
        groups = defaultdict(dict)
        for graph, op, lo, hi, count, ns in rows:
            groups[graph][op] = (lo, hi, count, ns)
    # Keep full graphs with a complete set of four linears per cache write.
    # All other launches (including the logits head) share a residual bucket.
    residual = defaultdict(list)
    for graph, ops in list(groups.items()):
        if graph is not None and "cache" in ops and "linear" in ops and ops["linear"][2] == 4 * ops["cache"][2]:
            continue
        for op, stats in groups.pop(graph).items():
            residual[op].append(stats)
    groups[-1] = {op: (min(lo), max(hi), sum(counts), sum(times))
                  for op, rows in residual.items() for lo, hi, counts, times in [zip(*rows)]}
    print("graph,cache_grid_x,steps,marlin_calls,marlin_ns,attention_ns,combine_ns,direct_copy_ns,all_ns")
    for graph, ops in sorted(groups.items()):
        lo, hi, count, _ = ops["cache"]
        assert count % 36 == 0 and (graph == -1 or lo == hi)
        print(graph, lo if lo == hi else "mixed", count // 36, ops["linear"][2],
              *(ops.get(op, (0,))[-1] for op in ("linear", "attention", "combine", "copy")),
              sum(v[-1] for v in ops.values()), sep=",")


if __name__ == "__main__":
    serving()
    bench()
    graphs()
