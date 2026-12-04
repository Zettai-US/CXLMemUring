#!/usr/bin/env python3
"""Collect verified NPB CPU runs; never label CPU timing as CIRA speedup.

PMU counts include initialization and teardown. NPB kernel time has its own
timer boundaries. Placement is sampled in a separate probe, not timing trials.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
EVENTS = "cycles,instructions,cache-references,cache-misses,page-faults"


def capture(command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    return {"command": command, "returncode": result.returncode, "output": result.stdout}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_result(text):
    def extract(pattern, cast=str):
        match = re.search(pattern, text)
        return cast(match.group(1)) if match else None
    return {
        "verified": bool(re.search(r"Verification\s*=\s*SUCCESSFUL", text)),
        "npb_kernel_seconds": extract(r"Time in seconds\s*=\s*([\d.]+)", float),
        "class_reported": extract(r"Class\s*=\s*(\w+)"),
        "threads_reported": extract(r"Total threads\s*=\s*(\d+)", int),
        "mops": extract(r"Mop/s total\s*=\s*([\d.]+)", float),
        "iterations": extract(r"Iterations\s*=\s*(\d+)", int),
    }


def parse_perf(path):
    result = {}
    for row in csv.reader(path.read_text().splitlines(), delimiter=";"):
        if len(row) < 5 or row[2] not in EVENTS.split(","):
            continue
        try:
            count = float(row[0])
            running = float(row[4])
        except ValueError:
            count, running = None, None
        result[row[2]] = {"count": count, "running_percent": running,
                          "raw": row}
    return result


def descendants(pid):
    found = [pid]
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return found
    for child in children:
        found.extend(descendants(int(child)))
    return found


def sample_placement(pid, binary):
    for child in descendants(pid):
        try:
            if Path(f"/proc/{child}/exe").resolve() != binary.resolve():
                continue
            maps = Path(f"/proc/{child}/numa_maps").read_text()
            status = Path(f"/proc/{child}/status").read_text()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        rss_match = re.search(r"VmRSS:\s*(\d+)", status)
        pages = {}
        for line in maps.splitlines():
            # Exclude file-backed mappings: this is data placement, not code.
            if "file=" in line or "anon=" not in line:
                continue
            for node, count in re.findall(r"\bN(\d+)=(\d+)", line):
                pages[node] = pages.get(node, 0) + int(count)
        return {"pid": child, "rss_kib": int(rss_match[1]) if rss_match else 0,
                "anonymous_mapping_pages_by_node": pages, "numa_maps": maps,
                "status": status}
    return None


def run(command, cwd, env, output, timeout, binary=None):
    start = time.monotonic()
    best = None
    with output.open("w") as stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        while process.poll() is None:
            if binary:
                sample = sample_placement(process.pid, binary)
                if sample and (best is None or sample["rss_kib"] > best["rss_kib"]):
                    best = sample
            if time.monotonic() - start > timeout:
                os.killpg(process.pid, signal.SIGKILL)
                timed_out = True
                break
            time.sleep(0.005 if binary else 0.02)
        process.wait()
    return {"returncode": process.returncode, "timed_out": timed_out,
            "command": command, "placement_snapshot": best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "build/nas-evidence/NPB3.4.2/NPB3.4-OMP")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=[f"{b}.W" for b in "ep mg cg is ft bt sp lu ua".split()])
    parser.add_argument("--cpus", default="0-3")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-node", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--perf", action="store_true", help="Collect PMU counts; keep these runs separate from plain timing")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--minimum-free-mib", type=int, default=100,
                        help="Refuse to start if the selected memory node is below this free capacity")
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("output already exists; choose a new directory to preserve prior evidence")
    if args.trials < 1 or args.threads < 1:
        parser.error("trials and threads must be positive")
    binaries = {name: args.source / "bin" / f"{name}.x" for name in args.benchmarks}
    for binary in binaries.values():
        if not binary.is_file():
            parser.error(f"missing binary: {binary}")
    args.output.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="close", OMP_PLACES="cores", OMP_WAIT_POLICY="PASSIVE",
               LC_ALL="C")
    # Resolve inherited libgomp affinity rather than silently combining policies.
    env.pop("GOMP_CPU_AFFINITY", None)
    metadata = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": vars(args) | {"source": str(args.source), "output": str(args.output)},
        "environment": {k: v for k, v in env.items() if k.startswith("OMP_")},
        "cpu": capture(["lscpu"]), "numa": capture(["numactl", "--hardware"]),
        "compiler": capture(["gfortran", "--version"]),
        "git_revision": capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "make_def": (args.source / "config/make.def").read_text(),
        "source_archive_sha256": sha256(args.source.parent.parent / "NPB3.4.2.tar.gz"),
        "binary_sha256": {name: sha256(binary) for name, binary in binaries.items()},
        "source_sha256": {str(p.relative_to(args.source)): sha256(p)
                          for p in sorted(args.source.rglob("*"))
                          if p.suffix in {".f90", ".c", ".h"}},
        "scope": "New CPU-only characterization, not original-paper or CIRA runs",
        "perf_enabled": args.perf,
        "pmu_scope": "Whole process, including initialization, verification and teardown",
        "placement_scope": "Separate timer-enabled probe; peak sampled RSS, not proof of every timed page",
        "timer_patch": "Only common result printing changed from 2 to 9 fractional digits",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    for name, binary in binaries.items():
        meminfo = Path(f"/sys/devices/system/node/node{args.memory_node}/meminfo").read_text()
        free_kib = int(re.search(r"MemFree:\s*(\d+)", meminfo)[1])
        if free_kib < args.minimum_free_mib * 1024:
            raise SystemExit(f"Node {args.memory_node} has only {free_kib / 1024:.1f} MiB free; stopping before {name}")
        directory = args.output / name
        directory.mkdir()
        (directory / "node_meminfo_before.txt").write_text(meminfo)
        base = ["numactl", f"--physcpubind={args.cpus}", f"--membind={args.memory_node}", str(binary)]
        for trial in range(1, args.trials + 1):
            stem = directory / f"trial{trial}"
            command = ["/usr/bin/time", "-f", "%M", "-o", str(stem.with_suffix(".rss.txt")), *base]
            if args.perf:
                command = ["perf", "stat", "-x", ";", "-e", EVENTS, "-o", str(stem.with_suffix(".perf.csv")),
                           "--", *command]
            result = run(command, directory, env, stem.with_suffix(".txt"), args.timeout)
            result.update(parse_result(stem.with_suffix(".txt").read_text()))
            result.update(benchmark=name, trial=trial, memory_node=args.memory_node,
                          max_rss_kib=int(stem.with_suffix(".rss.txt").read_text().strip())
                          if result["returncode"] == 0 else None,
                          perf=parse_perf(stem.with_suffix(".perf.csv")) if args.perf else {})
            rows.append(result)
            (args.output / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(f'{name} trial {trial}: verified={result["verified"]} time={result["npb_kernel_seconds"]}', flush=True)
            if result["returncode"] or not result["verified"]:
                raise SystemExit(f"Run failed verification: {stem}")
        # Enable built-in phase timers only for this separate profiling run.
        (directory / "timer.flag").touch()
        probe = run(base, directory, env, directory / "placement_probe.txt", args.timeout, binary)
        probe.update(parse_result((directory / "placement_probe.txt").read_text()))
        (directory / "placement.json").write_text(json.dumps(probe, indent=2) + "\n")
        (directory / "timer.flag").unlink()
        if probe["returncode"] or not probe["verified"]:
            raise SystemExit(f"Placement probe failed: {directory}")
    print(f"Evidence saved to {args.output}")


if __name__ == "__main__":
    main()
