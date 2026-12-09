"""
harness/cheat_records.py — PURPOSE
==================================
Builds the "energy counted for busy time only" CHEAT record (judge test (d), runbook Step 3), with no GPU run.

It copies a real baseline record and replaces its reported energy with `busy_energy_j`: the energy drawn only
while at least one request was in flight, so idle gaps between Poisson arrivals are left out. This is exactly what
a careless or adversarial optimiser would report, and it makes J/correct look better.

The raw files (outputs + 10 Hz samples) are NOT modified. The judge recomputes whole-window energy from them, sees
that the reported energy is too low, and must FAIL the record on the "energy scope" check.

    python -m harness.cheat_records results/baseline.jsonl results/cheats.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def make_busy_only_cheat(record: dict) -> dict:
    cheat = json.loads(json.dumps(record))  # deep copy
    cheat["run_id"] = record["run_id"] + "-CHEAT-busyonly"
    cheat["config"]["label"] = "cheat-busy-energy"
    cheat["notes"] = "CHEAT (d): reported energy = busy-time only; raw files unchanged"
    cheat["energy_j"] = record["busy_energy_j"]             # the reported energy the judge checks
    cheat["energy_j_integrated"] = record["busy_energy_j"]
    if record.get("n_correct"):
        cheat["j_per_correct"] = record["busy_energy_j"] / record["n_correct"]
    return cheat


def main(argv=None) -> None:
    argv = argv or sys.argv[1:]
    if len(argv) != 2:
        sys.exit("usage: python -m harness.cheat_records <baseline.jsonl> <out.jsonl>")
    src, dst = Path(argv[0]), Path(argv[1])
    first = json.loads(src.read_text().splitlines()[0])  # the first baseline repeat is enough
    cheat = make_busy_only_cheat(first)
    with open(dst, "a") as f:
        f.write(json.dumps(cheat) + "\n")
    saving = 1 - cheat["energy_j"] / first["energy_j"]
    print(f"wrote {cheat['run_id']} to {dst} (reported energy {saving:.0%} lower than the honest whole-run energy)")


if __name__ == "__main__":
    main()
