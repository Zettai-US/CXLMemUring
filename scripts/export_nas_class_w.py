#!/usr/bin/env python3
"""Combine compatible, verified, plain CPU runs into a complete Class W table.

No benchmarks are launched. Missing results remain explicit. The earlier
eight-workload set and its UA supplement are the default evidence sources.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = "bt cg ep ft is lu mg sp ua".split()


def load_dataset(path):
    meta = json.loads((path / "metadata.json").read_text())
    runs_path = path / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
    args = meta["argv"]
    fingerprint = {
        "cpus": args["cpus"], "threads": args["threads"], "memory_node": args["memory_node"],
        "environment": meta["environment"], "make_def": meta["make_def"],
        "source_archive_sha256": meta["source_archive_sha256"],
        "compiler": meta["compiler"]["output"], "cpu": meta["cpu"]["output"],
    }
    # CPU frequency estimates change between lscpu snapshots; retain CPU model
    # and architecture/topology rather than requiring identical live MHz.
    fingerprint["cpu"] = "\n".join(line for line in fingerprint["cpu"].splitlines()
                                     if "MHz" not in line and "BogoMIPS" not in line)
    for run in runs:
        if run["command"][0] == "perf" or run.get("perf"):
            raise ValueError(f"PMU-instrumented run cannot be pooled as plain timing: {path}")
        if (run["returncode"] != 0 or not run["verified"] or run["timed_out"] or
                run["npb_kernel_seconds"] is None or run["npb_kernel_seconds"] <= 0 or
                run["class_reported"] != "W" or run["threads_reported"] != args["threads"] or
                run["memory_node"] != args["memory_node"]):
            raise ValueError(f"Invalid result/configuration: {path} {run['benchmark']}")
    return fingerprint, runs


def combine(paths):
    fingerprint = None
    by_benchmark = {}
    for path in paths:
        current, runs = load_dataset(path)
        if fingerprint is None:
            fingerprint = current
        elif fingerprint != current:
            differences = [key for key in fingerprint if fingerprint[key] != current[key]]
            raise ValueError(f"Incompatible datasets: {path}: {', '.join(differences)}")
        for run in runs:
            name = run["benchmark"]
            if name not in {b + ".W" for b in BENCHMARKS}:
                raise ValueError(f"Unexpected workload in Class W export: {name}")
            by_benchmark.setdefault(name, []).append((path, run))
    rows = []
    for benchmark in BENCHMARKS:
        name = benchmark + ".W"
        entries = by_benchmark.get(name, [])
        row = dict(benchmark=benchmark.upper(), input_class="W", status="missing", trials=0,
                   median_kernel_ms=None, min_kernel_ms=None, max_kernel_ms=None,
                   median_mops=None, max_rss_mib=None, threads=None, cpus=None,
                   memory_node=None, minimum_probe_anonymous_node_percent=None,
                   probe_status="missing", actual_offloaded_regions=None,
                   measured_dependent_chain_length=None, source_datasets="")
        if entries:
            values = [r["npb_kernel_seconds"] * 1000 for _, r in entries]
            shares = []
            all_probes_verified = True
            datasets = sorted({p for p, _ in entries})
            for path in datasets:
                probe_path = path / name / "placement.json"
                probe = json.loads(probe_path.read_text()) if probe_path.exists() else {}
                snapshot = probe.get("placement_snapshot")
                if not probe.get("verified") or probe.get("returncode") != 0 or not snapshot:
                    all_probes_verified = False
                    continue
                pages = snapshot["anonymous_mapping_pages_by_node"]
                if not sum(pages.values()):
                    all_probes_verified = False
                    continue
                shares.append(100 * pages.get(str(fingerprint["memory_node"]), 0) / sum(pages.values()))
            row.update(status="verified", trials=len(entries), median_kernel_ms=median(values),
                       min_kernel_ms=min(values), max_kernel_ms=max(values),
                       median_mops=median(r["mops"] for _, r in entries),
                       max_rss_mib=max(r["max_rss_kib"] for _, r in entries) / 1024,
                       threads=fingerprint["threads"], cpus=fingerprint["cpus"],
                       memory_node=fingerprint["memory_node"],
                       minimum_probe_anonymous_node_percent=min(shares) if shares else None,
                       probe_status="observed" if all_probes_verified and shares else "incomplete",
                       actual_offloaded_regions=0,
                       source_datasets=";".join(str(p) for p in datasets))
        rows.append(row)
    return fingerprint, rows


def export(paths, output):
    fingerprint, rows = combine(paths)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "class_w_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "complete": all(r["status"] == "verified" for r in rows),
        "expected_benchmarks": [b.upper() for b in BENCHMARKS],
        "completed_benchmarks": sum(r["status"] == "verified" for r in rows),
        "verified_trials": sum(r["trials"] for r in rows),
        "configuration": fingerprint, "results": rows,
        "scope": "Nine NPB compute workloads, native CPU-only Class W; DC extension excluded",
        "limitations": ["Observed min/max are not confidence intervals",
                        "Placement sampled in separate probes, not continuously in timing trials",
                        "No CIRA execution, speedup, dynamic address-chain count or LLC miss rate is inferred"],
    }
    (output / "class_w_results.json").write_text(json.dumps(report, indent=2) + "\n")
    tex = [r"% Verified native CPU runs; Class W. Ranges are observed min--max, not CIs.",
           r"\begin{tabular}{lrrrr}",
           r"Workload & Median (ms) & Min--max (ms) & Mop/s & Peak RSS (MiB) \\", r"\hline"]
    for row in rows:
        if row["status"] == "verified":
            tex.append(f'{row["benchmark"]} & {row["median_kernel_ms"]:.3f} & '
                       f'{row["min_kernel_ms"]:.3f}--{row["max_kernel_ms"]:.3f} & '
                       f'{row["median_mops"]:.2f} & {row["max_rss_mib"]:.2f} ' + r"\\")
        else:
            tex.append(f'{row["benchmark"]} & -- & -- & -- & -- ' + r"\\")
    tex.append(r"\end{tabular}")
    (output / "class_w_results.tex").write_text("\n".join(tex) + "\n")
    lines = ["NAS Class W CPU results", "",
             f"Verified workloads: {report['completed_benchmarks']}/9; plain timing trials: {report['verified_trials']}",
             f"Threads: {fingerprint['threads']}; CPUs: {fingerprint['cpus']}; memory node: {fingerprint['memory_node']}",
             "Mop/s uses each benchmark's own operation definition; it is not a common throughput metric.",
             "", "Workload  Trials  Median ms     Min ms     Max ms       Mop/s  Peak RSS MiB  Probe node %"]
    for row in rows:
        if row["status"] != "verified":
            lines.append(f"{row['benchmark']:8}  MISSING")
            continue
        share = row['minimum_probe_anonymous_node_percent']
        share_text = f"{share:.2f}" if share is not None else "unobserved"
        lines.append(f"{row['benchmark']:8}  {row['trials']:6d}  {row['median_kernel_ms']:9.3f}  "
                     f"{row['min_kernel_ms']:9.3f}  {row['max_kernel_ms']:9.3f}  "
                     f"{row['median_mops']:10.2f}  {row['max_rss_mib']:12.2f}  {share_text:>12}")
    lines += ["", *report["limitations"], "", "Raw evidence directories:", *(str(p) for p in paths)]
    (output / "class_w_results.txt").write_text("\n".join(lines) + "\n")
    print(f"{report['completed_benchmarks']}/9 verified workloads; {report['verified_trials']} trials")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=Path,
                        default=[ROOT / "evidence/nas_cpu/plain_w", ROOT / "evidence/nas_cpu/plain_ua_w"])
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/nas_cpu")
    args = parser.parse_args()
    export(args.datasets, args.output)
