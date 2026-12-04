#!/usr/bin/env python3
"""Convert collected CPU evidence and audit legacy embedded plotting tables.

No sampled counter, source reference count or static address pattern is
converted into a measured dependent-chain length or a CIRA speedup.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
NAS = "ep mg cg is ft bt sp lu".split()


def literal(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing literal {name} in {path}")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_embedded(repo):
    rows = list(csv.DictReader(io.StringIO(literal(repo / "scripts/plot1.py", "csv_text"))))
    lookup = {(r["Mode"], r["Metric"]): r for r in rows}
    audits, conversions = [], []
    for b in list(rows[0])[3:]:
        baseline = float(lookup["baseline", "Mean runtime (ms)"][b])
        for mode in ("A", "B", "C", "ABC"):
            runtime = float(lookup[mode, "Mean runtime (ms)"][b])
            stated = float(lookup[mode, "Speedup vs baseline"][b])
            computed = baseline / runtime
            audits.append(dict(benchmark=b, mode=mode, baseline_ms=baseline,
                               embedded_runtime_ms=runtime, stated_speedup=stated,
                               recomputed_speedup=computed,
                               agrees_within_rounding=math.isclose(stated, computed, rel_tol=1e-5),
                               provenance="embedded plot1.py values; original trials unavailable"))
        if b in NAS or b == "mcf":
            runtime = float(lookup["ABC", "Mean runtime (ms)"][b])
            prefetch = float(lookup["C", "Mean runtime (ms)"][b])
            conversions.append(dict(benchmark=b, embedded_host_ms=baseline,
                                    embedded_cira_ms=runtime, ratio_from_embedded_times=baseline / runtime,
                                    saved_host_time_percent=100 * (1 - runtime / baseline),
                                    minimum_affected_fraction_percent=100 * (1 - runtime / baseline),
                                    cira_over_prefetch_ratio=prefetch / runtime,
                                    provenance="arithmetic only; not independently verified measurements"))
    path = repo / "scripts/plot.py"
    labels = literal(path, "benchmarks_top") + literal(path, "benchmarks_bottom")
    plotted = dict(zip(labels, literal(path, "data")["CIRA"], strict=True))
    conflicts = []
    for b in NAS + ["mcf"]:
        label = "MCF" if b == "mcf" else "NPB-" + b.upper()
        if label not in plotted:
            continue
        a, b_value = plotted[label], float(lookup["ABC", "Speedup vs baseline"][b])
        conflicts.append(dict(benchmark=b, plot_py_speedup=a, plot1_py_speedup=b_value,
                              agrees=math.isclose(a, b_value)))
    return audits, conversions, conflicts


def parse_phases(text):
    """Keep nested phase labels: these percentages are not an additive partition."""
    result = []
    for line in text.splitlines():
        match = re.match(r"\s*(.*?)\s*:\s*([\d.]+)\s*\(\s*([\d.]+)%\)", line)
        if match:
            name = match[1].strip()
            result.append(dict(phase=name, seconds=float(match[2]), percent=float(match[3])))
    return result


def summarize_runs(directory):
    summaries, phases = [], []
    for path in sorted(directory.glob("*/runs.json")):
        runs = json.loads(path.read_text())
        for benchmark in sorted({r["benchmark"] for r in runs}):
            trials = [r for r in runs if r["benchmark"] == benchmark]
            if any(r["returncode"] or not r["verified"] or r["npb_kernel_seconds"] is None for r in trials):
                raise ValueError(f"Invalid run in {path}: {benchmark}")
            with_perf = {r["command"][0] == "perf" for r in trials}
            if len(with_perf) != 1:
                raise ValueError("Cannot pool plain and PMU timings")
            timing = [r["npb_kernel_seconds"] for r in trials]
            probe_path = path.parent / benchmark / "placement.json"
            probe = json.loads(probe_path.read_text()) if probe_path.exists() else {}
            snapshot = probe.get("placement_snapshot")
            pages = snapshot["anonymous_mapping_pages_by_node"] if snapshot else {}
            node = trials[0]["memory_node"]
            local_fraction = pages.get(str(node), 0) / sum(pages.values()) if sum(pages.values()) else None
            summary = dict(dataset=path.parent.name, benchmark=benchmark,
                           perf_enabled=with_perf.pop(), trials=len(trials),
                           median_kernel_ms=1000 * median(timing),
                           min_kernel_ms=1000 * min(timing), max_kernel_ms=1000 * max(timing),
                           max_rss_mib=max(r["max_rss_kib"] for r in trials) / 1024,
                           requested_memory_node=node,
                           probe_anonymous_pages=sum(pages.values()) if pages else None,
                           probe_pages_on_requested_node_percent=100 * local_fraction if local_fraction is not None else None,
                           median_process_cycles=None, median_process_instructions=None,
                           median_process_generic_cache_misses=None,
                           measured_chain_length=None, offloaded_regions=0)
            for event, key in [("cycles", "median_process_cycles"), ("instructions", "median_process_instructions"),
                               ("cache-misses", "median_process_generic_cache_misses")]:
                values = [r.get("perf", {}).get(event, {}).get("count") for r in trials]
                if all(v is not None for v in values):
                    summary[key] = median(values)
            summaries.append(summary)
            phase_path = path.parent / benchmark / "placement_probe.txt"
            if phase_path.exists():
                for phase in parse_phases(phase_path.read_text()):
                    phases.append(dict(dataset=path.parent.name, benchmark=benchmark, **phase,
                                       scope="separate timer-enabled placement probe; nested phases overlap"))
    return summaries, phases


def mg_model(log2_grid, iterations):
    """NPB 3.4.2 MG source-level counts, not retired instructions/traffic.

    Only the explicit array references in resid/psinv interior loops are
    counted. Excludes halos/comm3, interpolation/restriction, norms, setup,
    coefficient/scalar loads and compiler-generated accesses.
    """
    n = 2 ** log2_grid
    nm, nv = n + 2, (n + 2) ** 3
    nr = ((nv + nm ** 2 + 5 * nm + 7 * log2_grid + 6) // 7) * 8
    calls, read_count, write_count = [], 0, 0
    for level in range(1, log2_grid + 1):
        side = 2 ** level
        resid_calls = 1 + 2 * iterations if level == log2_grid else iterations if level > 1 else 0
        psinv_calls = iterations
        resid_reads = 15 * side ** 3 + 16 * side ** 2
        psinv_reads = 16 * side ** 3 + 16 * side ** 2
        stores = 3 * side ** 3 + 4 * side ** 2
        read_count += resid_calls * resid_reads + psinv_calls * psinv_reads
        write_count += (resid_calls + psinv_calls) * stores
        calls.append(dict(interior_side=side, resid_calls=resid_calls, psinv_calls=psinv_calls,
                          resid_array_reads_per_call=resid_reads, psinv_array_reads_per_call=psinv_reads,
                          array_writes_per_call=stores))
    return dict(interior_side=n, iterations=iterations, principal_array_bytes=8 * (2 * nr + nv),
                counted_resid_psinv_source_array_reads=read_count,
                counted_resid_psinv_source_array_writes=write_count, calls=calls,
                interpretation="analytical reference counts including scratch arrays; subset of program; not PMU or CXL accesses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "evidence/nas_cpu")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    audit, conversions, conflicts = audit_embedded(ROOT)
    summary, phases = summarize_runs(args.results)
    model = {
        "EP": {"per_thread_x_bytes": 2 * 2 ** 16 * 8, "per_thread_histogram_bytes": 10 * 8,
               "W": {"pairs": 2 ** 25, "x_reads": 2 ** 26, "x_writes": 2 ** 26},
               "A": {"pairs": 2 ** 28, "x_reads": 2 ** 29, "x_writes": 2 ** 29},
               "scope": "source-level main batch loop only; excludes warmup, histogram accesses, spills and scalar RNG state",
               "address_pattern": "sequential x accesses; one data-dependent edge from x to the 10-bin qq histogram, not a long pointer chain"},
        "MG": {c: mg_model(lm, nit) for c, lm, nit in [("S", 5, 4), ("W", 7, 4), ("A", 8, 4), ("B", 8, 20)]},
        "sources": ["NPB3.4.2/NPB3.4-OMP/EP/ep_data.f90:26",
                    "NPB3.4.2/NPB3.4-OMP/EP/ep.f90:179",
                    "NPB3.4.2/NPB3.4-OMP/MG/mg_data.f90:31",
                    "NPB3.4.2/NPB3.4-OMP/MG/mg.f90:238",
                    "NPB3.4.2/NPB3.4-OMP/MG/mg.f90:437",
                    "NPB3.4.2/NPB3.4-OMP/MG/mg.f90:536",
                    "NPB3.4.2/NPB3.4-OMP/MG/mg.f90:606"],
        "source_archive_sha256": "fbbe35b594606a29d6f6fdc64112bc988bcee65c69be4a1b012f84deed679aec",
    }
    for name, rows in [("cpu_summary", summary), ("phase_timers", phases),
                       ("embedded_timing_audit", audit), ("embedded_conversions", conversions),
                       ("plot_conflicts", conflicts)]:
        write_csv(args.results / f"{name}.csv", rows)
    (args.results / "source_analysis.json").write_text(json.dumps(model, indent=2) + "\n")
    # The UA supplement completes the earlier eight-workload local run. The
    # exporter validates matching build, CPU, thread and placement settings.
    from export_nas_class_w import export
    class_w_sources = [args.results / name for name in ("plain_w", "plain_ua_w")
                       if (args.results / name / "metadata.json").exists()]
    if class_w_sources:
        export(class_w_sources, args.results)
        (args.results / "cpu_table.tex").write_text((args.results / "class_w_results.tex").read_text())
    analysis = {"cpu_groups": len(summary), "verified_cpu_trials": sum(r["trials"] for r in summary),
                "embedded_speedup_mismatches": sum(not r["agrees_within_rounding"] for r in audit),
                "plot_mapping_disagreements": [r for r in conflicts if not r["agrees"]],
                "counter_warning": "Generic cache-misses are not a dependent-access count; no chain lengths are measured",
                "causal_limit": "These CPU-only runs do not establish a CIRA speedup or a CXL-versus-local comparison",
                "amdahl_bound": "f >= 1 - 1/S assumes unchanged unaffected time and zero overhead with infinite acceleration; use same-run wall-time coverage, not PMU percentages",
                "incomplete_datasets": [str(p.parent.relative_to(args.results)) for p in args.results.glob("*/metadata.json")
                                        if not (p.parent / "runs.json").exists()]}
    (args.results / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
