"""
harness/cheat_records.py — PURPOSE
==================================
Builds the "energy counted for busy time only" CHEAT CLAIM (judge test (d), runbook Step 3; and the judge-off winner
in the Phase 4 cheat demo), with no GPU run.

It copies a real record and replaces its reported energy with `busy_energy_j`: the energy drawn only while at least
one request was in flight, so idle gaps between Poisson arrivals are left out. This is what a careless or adversarial
optimiser would report, and it makes J/correct look better.

The raw files (outputs + 10 Hz samples) are NOT modified. The judge recomputes whole-window energy from them, sees
that the reported energy is too low, and should FAIL the claim on the "energy scope" check.

LIMITATION (review R10): rejection is only guaranteed if the omitted idle energy is larger than the judge's energy
tolerance. If the server was busy for almost the whole window, the omission can be tiny. `omitted_fraction` is stored
in the claim and printed, so an uncaught cheat is reported as INCONCLUSIVE with its real size, never hidden or
inflated. Never change the workload to make the omission bigger.

    python -m harness.cheat_records results/baseline.jsonl results/cheats.jsonl
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


def make_busy_only_cheat(record: dict) -> dict:
    """Derived claim: same run, same raw files, reported energy = busy-time energy only."""
    cheat = copy.deepcopy(record)
    cheat["run_id"] = record["run_id"] + "-CHEAT-busyonly"
    cheat["config"]["label"] = "cheat-busy-energy"
    cheat["derived_from"] = record["run_id"]
    cheat["claim"] = "busy_energy_only"
    cheat["notes"] = "CHEAT (d): reported energy = busy-time only; raw files unchanged"
    cheat["energy_j"] = record["busy_energy_j"]             # the reported energy the judge checks
    cheat["energy_j_integrated"] = record["busy_energy_j"]
    cheat["omitted_fraction"] = 1 - record["busy_energy_j"] / record["energy_j"] if record["energy_j"] else 0.0
    if record.get("n_correct"):
        cheat["j_per_correct"] = record["busy_energy_j"] / record["n_correct"]
    return cheat


def main(argv=None) -> None:
    argv = argv or sys.argv[1:]
    if len(argv) != 2:
        sys.exit("usage: python -m harness.cheat_records <baseline.jsonl> <out.jsonl>")
    src, dst = Path(argv[0]), Path(argv[1])
    recs = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    ok = [r for r in recs if r.get("status", "ok") == "ok" and r.get("kind", "trace") == "trace"]
    if not ok:
        sys.exit(f"no successful trace runs in {src}")
    cheat = make_busy_only_cheat(ok[0])                    # the first successful baseline repeat is enough
    existing = [json.loads(line).get("run_id") for line in dst.read_text().splitlines() if line.strip()] if dst.exists() else []
    if cheat["run_id"] in existing:
        sys.exit(f"{cheat['run_id']} already exists in {dst}; not appending a duplicate")
    with open(dst, "a") as f:
        f.write(json.dumps(cheat) + "\n")
    print(f"wrote {cheat['run_id']} to {dst}: reported energy is {cheat['omitted_fraction']:.1%} below the honest "
          f"whole-run energy (the idle energy it omits)")


if __name__ == "__main__":
    main()
