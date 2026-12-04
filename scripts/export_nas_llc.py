#!/usr/bin/env python3
"""Freeze completed NAS records for publication without copying live streams.

The input collector atomically updates runs.json. Capture that list once, copy
only its finished run directories, and rebuild the CSV from those same rows.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path
import shutil


def export(source, destination):
    source = source.resolve()
    rows = json.loads((source / "runs.json").read_text())
    meta = json.loads((source / "metadata.json").read_text())
    expected = meta["arguments"]["benchmarks"]
    repeats = int(meta["arguments"].get("repeats", 1))
    with (source / "summary.csv").open(newline="") as f:
        fields = next(csv.reader(f))
    destination.mkdir(parents=True, exist_ok=False)
    for filename in ("metadata.json", "memory_plan.csv", "measure_nas_llc.py", "nas_llc_hook.c",
                     "build_nas_llc.sh", "nas_memory_plan.py", "pilot_note.txt"):
        if (source / filename).is_file():
            shutil.copy2(source / filename, destination / filename)
    for row in rows:
        name = f"{row['benchmark']}.r{row['trial']}"
        shutil.copytree(source / name, destination / name)
    (destination / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (destination / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    done = {n: sum(r["benchmark"] == n and r.get("status") == "verified" for r in rows) for n in expected}
    pending = [n for n in expected if done[n] < repeats]
    status = {"status": "complete" if not pending else "partial_snapshot",
              "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "source_directory": str(source), "completed_records": len(rows),
              "expected_records": len(expected) * repeats, "pending_workloads": pending,
              "note": "Immutable snapshot of finished records. Pending work may still be running on the source host."}
    (destination / "current.json").write_text(json.dumps(status, indent=2) + "\n")
    (destination / "snapshot.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    print(json.dumps(export(args.source, args.destination), indent=2))
