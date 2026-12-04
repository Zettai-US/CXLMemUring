# NAS LLC results

This is an **in-progress snapshot**, captured on 2026-12-04. Five of the nine
full D/E workloads have finished: IS-D, MG-D, CG-D, FT-D and BT-D. All passed
standard NAS verification. The remaining workloads continue on the source host and are
listed as pending; missing values are not zero measurements.

![NAS LLC request miss rate](primary/figures/nas_llc_miss_rate.png)

- [PDF figure](primary/figures/nas_llc_miss_rate.pdf)
- [SVG figure](primary/figures/nas_llc_miss_rate.svg)
- [Measured results CSV](primary/summary.csv)
- [Readable result table](primary/summary.txt)
- [LaTeX table](primary/paper_table.tex)
- [Source-derived class memory sizes](primary/memory_plan.csv)
- [Snapshot manifest](primary/snapshot.json)
- [Full measurement method](../../docs/nas_llc_profiling.md)

## Scope

The primary data use 24 physical cores, CPUs 0-23, on the Threadripper 7960X,
with strict memory allocation to CXL NUMA node 1. The ratio is L3 misses divided
by coherent L3 requests, using AMD L3 counters filtered to originating SMT0
threads during each standard NPB timed region. Sibling SMT1 counts are saved
separately. Other work on CPUs 0-23 can still contribute.

The measured miss ratios are IS-D 67.647%, MG-D 93.957%, CG-D 21.361%,
FT-D 10.555%, and BT-D 77.298%. Peak process RSS spans 10.675–80.090 GiB.
Each workload has one full verified run. FT-D passes the current screening
checks; the other four are flagged because an estimated idle background rate
exceeds the 1% threshold. BT-D's idle access estimate is 32.383%, so its ratio
particularly needs review. No background subtraction or uncertainty estimate
is applied; these are not yet final publication results.

Each completed workload directory includes raw per-CCX counters, idle controls,
NAS verification output, peak RSS, sampled NUMA placement and cgroup evidence.
The archive hash, compiler flags, binary hashes and collector hashes are in
`primary/metadata.json`. Archived collector sources match that recorded run.

## Other evidence

- `checks/class_s_smt0`: all nine Class S collector checks passed verification.
- `checks/class_s_whole_socket`: earlier whole-socket Class S checks.
- `pilot_whole_socket`: one full verified MG-D pilot, using a different counter
  scope. Do not pool its miss ratio with the primary SMT0-filtered measurements.
- [CPU characterization evidence](../nas_cpu): separate local-memory class-W
  timing and profiling trials, plus EP/MG scaling, source analysis and audits.
- [CPU interpretation and limitations](../../docs/nas_rebuttal.md).

The Class S checks and class-W CPU evidence are not substitutes for the D/E
CXL measurements. The nine-workload sweep is BT, CG, EP, FT, IS, LU, MG, SP and
UA. DC has no D/E class and is outside this experiment.

## Recreate a snapshot and figure

```bash
python3 scripts/export_nas_llc.py /path/to/live/run /path/to/new/snapshot
python3 scripts/plot_nas_llc.py /path/to/new/snapshot
python3 scripts/summarize_nas_llc.py /path/to/new/snapshot
```

`plot_nas_llc.py --watch-pid PID` updates local figures when completed data or
run state changes. This Git snapshot does not update itself.
