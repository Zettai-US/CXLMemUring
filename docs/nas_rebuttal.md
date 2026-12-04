# NAS CPU evidence for the mechanism rebuttal

The consolidated nine-workload Class W results, including UA, are in
[class_w_results.txt](../evidence/nas_cpu/class_w_results.txt), with a
[CSV](../evidence/nas_cpu/class_w_results.csv) and
[LaTeX table](../evidence/nas_cpu/class_w_results.tex). The eight-workload
table below describes the original local run; UA is collected separately
with matching build, thread and placement settings and exported with it.

New CPU measurements support a distinction between EP's small reusable buffers
and MG's regular stencil traffic. They do **not** establish that long dependent
memory chains explain the paper's approximately 1.6x CIRA speedup. The original
NAS device runs, their exact input classes, and their placement records remain
unavailable in this checkout.

## New measurements in this branch

Following the [NVIDIA NPB guide](https://nvidia.github.io/grace-cpu-benchmarking-guide/benchmarks/NPB/index.html),
we built NASA NPB 3.4.2 OpenMP. This is a new experiment on an AMD Ryzen
Threadripper 7960X, **not a reproduction of NVIDIA's Grace results**. We used
GCC/gfortran 15.2, `-O3 -g -fopenmp -fno-omit-frame-pointer`, four threads,
`OMP_DYNAMIC=FALSE`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, and
`OMP_WAIT_POLICY=PASSIVE`. `numactl --physcpubind=0-3 --membind=0` keeps the
threads in one 32 MiB L3 domain and requests node-0 memory. The CPU has four
separate 32 MiB L3 instances; its aggregate 128 MiB is not the cache capacity
accessible as a single local L3 by these four cores.

Each row is the median of three plain runs using NPB's internal kernel timer.
The range is the observed minimum and maximum, **not a confidence interval**.
All runs passed NPB's verification. Only timer output precision was changed
from two to nine fractional digits; workload sizes and algorithms were not
changed. PMU counting and built-in phase timers were collected separately.

| NPB class W | Median kernel time (ms) | Observed range (ms) | Peak process RSS (MiB) |
|---|---:|---:|---:|
| EP | 96.961 | 96.671–98.443 | 7.73 |
| MG | 26.162 | 25.829–26.212 | 58.77 |
| CG | 37.865 | 37.770–38.389 | 16.37 |
| IS | 5.801 | 5.545–5.872 | 9.53 |
| FT | 17.619 | 17.496–18.958 | 24.29 |
| BT | 320.665 | 317.815–327.765 | 5.79 |
| SP | 602.127 | 601.172–618.551 | 11.06 |
| LU | 605.693 | 604.721–606.869 | 8.14 |

The separate placement probe for every class-W workload observed all pages
in its resident anonymous, non-file-backed mappings on node 0. The exact
`/proc/PID/numa_maps` and process status snapshots are saved. This verifies the
sampled data mappings; it is not a continuous trace of every page in every timed
trial. Shared code/file mappings need not be local. Node-0 free memory was low,
so large class-D runs were not attempted. A capacity preflight stopped one
attempt before any benchmark started; that metadata is retained as
`local_w_timing`. The machine was shared, boost was enabled, and frequencies
were not locked. These are characterization runs, not publication-grade
estimates of small speedup differences.

Raw logs, commands, binary/source hashes, build flags and counters are in
[`evidence/nas_cpu`](../evidence/nas_cpu). The machine-readable
[CPU table](../evidence/nas_cpu/cpu_summary.csv) and
[LaTeX table](../evidence/nas_cpu/cpu_table.tex) preserve the plain and PMU groups.

## What each workload tells us

**No computation was offloaded in these GCC/OpenMP runs.** The following are
CPU kernels/algorithmic patterns, not a list of measured CIRA offload regions.
Phase percentages come from a separate timer-enabled class-W probe. Nested
timers overlap and must not all be summed.

| Workload | CPU evidence / kernels | Address-dependence interpretation |
|---|---|---|
| EP | Gaussian generation 70.85%; RNG 13.85% | Sequential random buffer; data-indexed update into a ten-bin histogram. RNG arithmetic recurrence is not a loaded-address chain. |
| MG | `resid` 52.31%; `psinv` 17.35%; restriction 8.95%; interpolation 9.02% | Regular structured-grid stencils. Neighbor values feed arithmetic, not subsequent grid addresses. |
| CG | Conjugate-gradient phase 99.51% | `p(colidx(k))` and `z(colidx(k))` are indirect gathers; one index-to-data edge in these expressions, not an arbitrarily long pointer walk. |
| IS | Benchmarking 21.27% of its full-process timer; initialization 74.99% | Key-indexed bucket/rank accesses. The full-process timer differs from the kernel timer in the table. |
| FT | FFT 91.65% | Structured multidimensional FFT accesses; a numerical dependence does not establish pointer chasing. |
| BT | Directional solves 28.71%, 29.07%, 30.21% | Structured block solves; numerical recurrences must be distinguished from address chains. |
| SP | RHS 38.71%; directional solves 15.80%, 16.32%, 17.13% | Structured grid and scalar solves; no dynamic pointer-chain statistic was measured. |
| LU | Lower solve 36.53%; upper solve 40.59%; RHS 20.55% | Structured triangular solves; no dynamic pointer-chain statistic was measured. |

See [phase_timers.csv](../evidence/nas_cpu/phase_timers.csv) and the pinned NASA
sources restored by the build script. NASA's
[benchmark descriptions](https://www.nas.nasa.gov/software/npb.html) identify
the algorithm families. Classification of the source expressions above is
source analysis, not a measurement of optimized machine-code dependence depth.

### EP: working set, counts and chain definition

`EP/ep_data.f90` sets `MK=16`, `NK=2^MK`, `NQ=10`. The thread-private
`x(2*NK)` is 1,048,576 bytes; `qq(0:NQ-1)` is 80 bytes per thread.
Four threads therefore use 4 MiB of random-number buffers, regardless of
whether EP runs class W or A. Increasing the number of random pairs increases
work, not the size of these buffers. The source's `x -> qq(l)` expression
contains one data-dependent address edge into a tiny histogram. Do not
describe all of EP as having literally zero indirection, or interpret its
random-number recurrence as a long remote pointer chain.

Class W generates 2^25 random pairs. The main batch loop performs 67,108,864
source-level writes to `x` and 67,108,864 source-level reads from `x`.
These are algorithmic array-reference counts across all threads, excluding
warmup, histogram updates and scalar state. They are **not DRAM transactions,
retired load instructions, or offloaded accesses**. Vectorization, register
reuse and caches change physical traffic.

The extra EP.A experiment performs eight times as many pairs and takes
775.688 ms median versus EP.W's 96.961 ms, approximately 8.00x the time.
Its peak RSS remains 7.77 MiB versus 7.73 MiB. This is evidence that more EP
work does not imply a correspondingly larger working set. It provides no
evidence for a long-chain CIRA mechanism.

### MG: footprint and a counted subset of source accesses

For a cubic interior of side `N=2^lm`, the reference allocation is:

```text
nm = N + 2
nv = nm^3
nr = 8 * floor((nv + nm^2 + 5*nm + 7*lm + 6) / 7)
principal-array bytes = 8 * (2*nr + nv)       # u(nr), r(nr), v(nv)
```

This gives 1.009 MiB for S, 55.381 MiB for W, and 431.690 MiB for A/B.
Class W's principal allocation exceeds the 32 MiB L3 domain used by our
threads, but allocation size alone does not establish the instantaneous
working set or a cache-miss rate. Class S measured 1.611 ms median; its very
short placement probe finished before a snapshot could be captured, so its
observed page placement is marked missing. Do not use an S/W timing ratio
as an isolated cache-effect estimate: work and grid dimensions change too.

For each `resid` call on an interior `N^3` grid, the explicit loops contain
`15*N^3 + 16*N^2` array reads and `3*N^3 + 4*N^2` array writes. For `psinv`,
the counts are `16*N^3 + 16*N^2` reads and the same write count. These include
scratch arrays. In the timed W run, `resid` executes nine times at the finest
level and four times at each intermediate level; `psinv` executes four times
at every level. The resulting **subset** is 458,588,672 source array reads
and 90,005,664 writes. It excludes halo exchange, restriction, interpolation,
norms, initialization, coefficients and scalar accesses. The exact per-level
counts and formulas are in [source_analysis.json](../evidence/nas_cpu/source_analysis.json).

This count explains substantial regular array work without claiming any
long pointer chain. Dynamic load counts and chain-length distributions still
require instrumentation of the actual executable/selected offload regions.

## What can and cannot be converted from the CPU profile

The `perf` events count the entire process, including initialization and
verification. They do not share the NPB kernel timer's boundaries. Generic
`cache-misses` is not a measured number of dependent loads, and its hardware
mapping has not been validated here as an LLC-load-miss event. Consequently,
we do not report a derived LLC miss rate, CXL traffic count, or average chain
length from these counters. Likewise, VTune CPU time is not wall time, and
memory-bound percentages have clocktick/pipeline-slot denominators;
[Intel documents these distinctions](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2024-0/window-summary-memory-usage.html).

Instrumented timing differs substantially: MG.W was 72.496 ms median with
`perf stat` versus 26.162 ms without it; CG.W was 225.612 versus 37.865 ms.
The groups are retained separately. The difference is an observed collection
effect under these settings, not evidence of memory placement or CIRA gain.

For a claimed speedup `S`, Amdahl's bound requires an affected baseline
wall-time fraction of at least `f = 1 - 1/S`, assuming unchanged unaffected
work, infinite acceleration of the affected work, and zero overhead. Thus
1.6x requires at least 37.5% of baseline wall time to be eliminated. For a
finite kernel acceleration `k` and overhead `h` as a fraction of baseline
time, the requirement becomes `f = (1 - 1/S + h)/(1 - 1/k)`. A CPU hotspot
percentage from a different run or an overlapping PMU percentage cannot be
substituted for this same-run wall-time fraction.

## Existing plotting data: unresolved provenance

`scripts/plot1.py` contains runtime and speedup literals, not raw trials.
All 32 NAS runtime/speedup pairs agree arithmetically, but this does not prove
they were independently measured. Across all workloads/modes, 49 of 84
runtime/speedup pairs disagree. `plot1.py` reconstructs plotted runtimes from
speedup literals instead of using its supplied per-mode runtime rows. This
can conceal those disagreements.

The two plot scripts also disagree on six shared NAS labels, including EP
(1.73x in `plot.py`, 1.46x in `plot1.py`) and MG (1.58x versus 1.73x).
Neither mapping has been silently corrected. See
[plot_conflicts.csv](../evidence/nas_cpu/plot_conflicts.csv) and
[embedded_timing_audit.csv](../evidence/nas_cpu/embedded_timing_audit.csv).

Arithmetic conversions of `plot1.py` for EP and MG are:

| Workload | Embedded host/CIRA times (ms) | Ratio | Minimum affected fraction | CIRA over prefetch-only ratio |
|---|---:|---:|---:|---:|
| EP | 165.000 / 113.014 | 1.46x | 31.51% | 1.058x |
| MG | 610.000 / 352.601 | 1.73x | 42.20% | 1.075x |

These are **unverified legacy-table arithmetic**, not new measurements.
The prefetch comparison cannot causally assign the gain without matched
configurations and independently measured runs.

## Connection to the compiler in this branch

`RegionFormation.cpp` clones an address-production slice to the device and
leaves the host copy in place; it should not be described as moving the entire
EP/MG numerical kernel. It requires `hasRemoteDependence`, implemented as at
least one memory read in the backward address slice. Pure fixed-base regular
index arithmetic does not meet that condition. Descriptor/base-pointer loads
in an actual frontend representation need to be inspected separately.

`BackwardSlice.cpp` computes a static load depth and adds one for the terminal
access. That metadata is not a dynamic traversal-length distribution. The
cost model has a depth-four profitability threshold, but `scripts/build.sh`
defaults to `require-profitable=false`, deferring the decision to later
profiling/runtime logic. A formed region alone therefore does not establish
either a long chain or profitable execution.

The branch's build script lists GAPBS, MCF, llama.cpp, MonetDB and DataFrame;
it has no NAS build route. Seven of the eight reference NAS workloads used
here are Fortran, while this branch's documented frontend is ClangIR for
C/C++. These CPU binaries are native GCC builds. There is no NAS conversion
trace from which to honestly report actual CIRA region counts, accesses, or
dynamic depths. All new runs offload zero regions by construction.

## Rebuttal wording supported now

> We agree that comparable speedups do not by themselves establish a
> dependent-chain mechanism. We added CPU-side characterization using NPB
> 3.4.2 OpenMP, with four cores fixed in one 32 MiB LLC domain and explicit
> node-0 allocation. Every Class W benchmark passed verification, and
> separate page-placement probes observed its anonymous data mappings on
> node 0. EP uses a 1 MiB random buffer and an 80-byte histogram per thread;
> its main work is random-number and Gaussian generation. MG uses regular
> stencils, with residual and smoothing phases accounting for 52.31% and
> 17.35% of its timer-enabled probe; its Class W principal arrays occupy
> 55.38 MiB. We therefore do not attribute EP/MG gains to long pointer chains
> on the basis of these CPU profiles. These added runs characterize the
> local-memory CPU baseline; they do not reproduce the reported CIRA gain.

Before claiming that the mechanism explains 1.6x, recover the original run
mapping and add matched CPU/CIRA runs with the paper's exact inputs, compiler
options, thread placement and memory allocation. Export actual offload-region
identities, invocation counts and a clearly defined dynamic address-depth
histogram. Measure kernel-scoped loads/LLC misses and verify buffer placement.
Run both CPU and CIRA with all relevant buffers local, as well as the paired
CXL placement, and report dispatch/synchronization overhead. CPU-only
conversions cannot supply these missing measurements.

## Reproduction

```bash
bash scripts/build_nas_cpu_evidence.sh
python3 scripts/collect_nas_cpu_evidence.py --output evidence/nas_cpu/repeat_plain_w
python3 scripts/collect_nas_cpu_evidence.py --output evidence/nas_cpu/repeat_pmu_w --perf
NAS_BENCHMARKS=ep NAS_CLASSES=A bash scripts/build_nas_cpu_evidence.sh
NAS_BENCHMARKS=mg NAS_CLASSES=S bash scripts/build_nas_cpu_evidence.sh
python3 scripts/collect_nas_cpu_evidence.py --output evidence/nas_cpu/repeat_scaling --benchmarks ep.A mg.S
python3 scripts/analyze_nas_cpu_evidence.py
python3 -m unittest discover -s tests -p 'test_nas_cpu_evidence.py'
```

Use fresh output paths: the collector refuses to overwrite evidence. The
default free-memory preflight is 100 MiB; the recorded plain/scaling runs
used 80 MiB after observing the largest W process below 60 MiB. Larger classes
need a substantially larger per-node capacity check. The source archive is
SHA-256 pinned in the build script. The build downloads the release from
[NASA](https://www.nas.nasa.gov/assets/npb/NPB3.4.2.tar.gz); the workload classes
are documented in [NASA's size table](https://www.nas.nasa.gov/software/npb_problem_sizes.html).
