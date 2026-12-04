# NAS LLC measurements on the Threadripper CXL host

This workflow runs full NASA NPB 3.4.2 OpenMP benchmarks and requires their
standard verification to pass. It measures coherent L3 request misses originating
from CPUs 0-23 during the benchmarks' own timed regions. It also records peak process RSS, sampled
anonymous-page placement, swap use, counter running time, and idle controls.

The initial run is new evidence. The older VTune scripts discover whichever
binaries happen to exist; the checkout contains no historical NAS results from
which to establish the earlier paper's D/E mix.

## Source and machine

The source archive is the exact version linked by the
[NVIDIA guide](https://nvidia.github.io/grace-cpu-benchmarking-guide/benchmarks/NPB/index.html):
[NASA NPB3.4.2.tar.gz](https://www.nas.nasa.gov/assets/npb/NPB3.4.2.tar.gz).
Its SHA-256 is `fbbe35b594606a29d6f6fdc64112bc988bcee65c69be4a1b012f84deed679aec`.
The guide's compiler commands target Grace; this build uses GCC/gfortran,
`-O3 -g -march=native -fopenmp`, and C's medium code model for large IS arrays.
Linker wrappers collect counters without modifying NAS algorithms, problem
sizes, iteration counts, verification, or timer implementations.

Observed machine: AMD Ryzen Threadripper 7960X, 24 physical cores / 48 logical
CPUs, four 32 MiB L3 caches. NUMA node 1 is memory-only. The CXL device reports
128 GiB (`0x2000000000` bytes); Linux reports 121.950 GiB online on node 1.
PCI identifies the controller as Montage `1b00:c002`; the device name alone
does not identify the vendor of its DRAM. The user identifies this as the
SK hynix test setup. Capture `metadata.json` for each run's actual machine state.

## D/E selection

Choose the largest of D/E that fits **including initialization workspace**.
Do not turn down iterations or change grids while retaining the standard class
label. The selected mix is D for BT, CG, FT, IS, LU, MG, SP and UA; E for EP.
UA-E is rejected by this release's `setparams` despite dormant parameters in
the source. EP-E increases work, while its random-number buffers remain small.

| Benchmark | D main arrays (GiB) | E main arrays (GiB) | Selected |
| --- | ---: | ---: | --- |
| BT | 10.679 | 166.365 | D |
| CG | 16.669 | 149.835 | D |
| EP, 24 threads | 0.023 | 0.023 | E |
| FT | 80.039 | 640.156 | D |
| IS, default buckets | 33.000 | 528.000 | D |
| LU | 8.647 | 134.692 | D |
| MG | 26.458 | 210.974 | D |
| SP | 11.187 | 174.287 | D |
| UA | 7.250 | unavailable | D |

These are source-derived major-array allocations, **not measured RSS or cache
working-set sizes**. The script `nas_memory_plan.py` preserves the calculations.
CG's temporary `v` and `iv` arrays are populated during matrix construction
and remain allocated; counting only the final sparse matrix understates its
capacity requirement. Final reporting uses measured peak RSS alongside this
planning table. FT-D and MG-D illustrate why "Class D is small" is not a
valid suite-wide assumption.

Coverage is the nine compute benchmarks BT, CG, EP, FT, IS, LU, MG, SP, UA.
The separate Data Cube extension, DC, defines neither D nor E and is outside
this D/E sweep; it must not be described as measured here.

## Counter meaning and limitations

On this Zen 4 host, `LLC-loads` is unsupported. Generic `cache-references` and
`cache-misses` map to L2 events (`0xff60` / `0x0964`), so their ratio must not be
called the LLC miss rate. The collection uses `amd_l3` after loading
`amd_uncore`, with one simultaneous event pair per CCX:

- All coherent L3 accesses: event `0x04`, mask `0xff`.
- L3 misses: event `0x04`, mask `0x01`.
- All slices and cores are selected. `ThreadMask=1` selects SMT0 (CPUs 0-23).
- A second simultaneous pair with `ThreadMask=2` records sibling SMT1 activity
  separately. Four counters run as one group on each CCX without multiplexing.

Definitions are in the
[Linux Zen 4 PMU event catalog](https://github.com/torvalds/linux/blob/master/tools/perf/pmu-events/arch/x86/amdzen4/cache.json)
and the
[AMD kernel PMU mapping](https://github.com/torvalds/linux/blob/master/arch/x86/events/amd/core.c).

The reported ratio is `100 * sum(CCX misses) / sum(CCX accesses)`.
It is an **SMT0-origin coherent L3 request miss ratio during the NAS timed
region**, not a retired demand-load miss ratio or a process-private counter.
The collector checks the local APIC-ID mapping and requires all 24 physical
cores on CPUs 0-23. Sibling-thread requests are excluded from the primary ratio.
The system has other active processes, including a VM. Idle controls before
and after each run estimate background activity on SMT0; no background subtraction
is performed. An estimate below 1% is a screening threshold, not proof that
the host was isolated throughout the run. Inspect these controls before using
the results in the paper, especially for EP's tiny memory footprint.

CG/MG use timer 2, IS timer 0, and the remaining workloads timer 1. LU's first
timer-1 interval is its one-iteration warmup and is skipped. FT's standard
timed region includes its timed setup phase. Verification runs to completion
after counter collection where the benchmark places it outside its timer.

## Running and reviewing

```bash
modprobe amd_uncore
bash scripts/build_nas_llc.sh
NAS_LLC_BENCHMARKS=ep NAS_LLC_CLASSES=E bash scripts/build_nas_llc.sh
python3 scripts/nas_memory_plan.py > /tmp/nas_memory_plan.csv
python3 scripts/measure_nas_llc.py \
  --output profile_results/nas_llc/new_full_run \
  --threads 24 --cpus 0-23 --node 1 --repeats 1
```

Run on this qualified machine with root access for the PMU and cgroup limits.
The collector never overwrites an output directory. Benchmarks run serially,
with strict NUMA binding and per-run memory cgroups that disallow swap. It
checks free/reclaimable capacity before starting and aborts under low global
available memory. It does not evict other jobs or change their affinities.

`summary.csv` and `runs.json` update after each completed workload.
`current.json` identifies the running benchmark. `summarize_nas_llc.py` can
refresh `summary.txt` and `paper_table.tex`, or watch a runner PID until it exits:

```bash
python3 scripts/summarize_nas_llc.py profile_results/nas_llc/new_full_run --watch-pid RUNNER_PID
```

The LaTeX table marks rows requiring review and never includes failed runs.
`plot_nas_llc.py RUN_DIRECTORY` exports PNG, PDF and SVG figures plus the plotted
data in `RUN_DIRECTORY/figures`. It leaves pending workloads blank and hatches
rows requiring review. `--watch-pid RUNNER_PID` refreshes those local figures
as completed results arrive. `export_nas_llc.py RUN_DIRECTORY NEW_DESTINATION`
freezes only finished records for a Git snapshot; it never copies an active
workload's partially written output as a completed result.

Each run directory contains
`stdout.txt` (standard NAS verification), `llc.json` (raw per-CCX counters),
`time.txt` (peak RSS), `placement.jsonl` (sampled NUMA maps), cgroup evidence,
and the two idle controls. A failed or unverified run is never a successful row.
`publication_candidate` requires verification, matching class/thread count,
valid counters, zero sampled swap, at least 99% sampled anonymous pages on
the target node, and both background estimates below 1%. This is a screening
flag only; publish the measurement scope and obtain repetitions for variability.

The Class S suite is a collector/verification check, not a substitute for
the full D/E measurements. All nine S workloads passed before the full sweep
was launched on 2026-12-04. A full MG-D pilot also passed, using 26.459 GiB
peak RSS with 100% sampled anonymous pages on node 1 and no swap. Its original
whole-socket counters are retained as a pilot, not mixed into the filtered sweep.
The initial full sweep has one repetition, so it
cannot by itself establish run-to-run uncertainty. Use `--repeats 3` for a
subsequent repeated experiment on a suitably quiet host.
