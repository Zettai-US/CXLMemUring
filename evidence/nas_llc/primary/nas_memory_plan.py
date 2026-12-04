#!/usr/bin/env python3
"""Main-array allocations from the pinned NASA NPB 3.4.2 OpenMP source.

These are allocation estimates, NOT measured RSS or cache working sets.
Sources: each benchmark's *_data.f90 (IS: is.c), and sys/setparams.c.
CG includes the v/iv initialization workspace, which remains allocated.
"""
import argparse
import csv
import sys


def rows(threads=24):
    result = []
    for cls, n, na, nonzer, nx, ny, nz in [
        ("D", 408, 1500000, 21, 2048, 1024, 1024),
        ("E", 1020, 9000000, 26, 4096, 2048, 2048),
    ]:
        grid = (n + 1) ** 2 * n
        cg_nz = na * (nonzer + 1) ** 2
        kz = 4 if cls == "D" else 8
        # colidx, rowstr, iv, arow, acol, v, aelt, a, x, z, p, q, r.
        cg_bytes = 24 * cg_nz + 12 * na * (nonzer + 1) + (48 + kz) * na + kz + 80
        mg_n, lm = (1024, 10) if cls == "D" else (2048, 11)
        nm = mg_n + 2
        nv = nm ** 3
        nr = ((nv + nm ** 2 + 5 * nm + 7 * lm + 6) // 7) * 8
        estimates = {
            "bt": 168 * grid,
            "cg": cg_bytes,
            "ep": threads * 8 * (2 ** 17 + 10) + 80,
            "ft": 40 * (nx + 1) * ny * nz,
            "is": 8 * (2 * 2 ** (31 if cls == "D" else 35) + 2 ** (27 if cls == "D" else 31)),
            "lu": 136 * grid + 16 * (n + 2) ** 2,
            "mg": 8 * (2 * nr + nv),
            "sp": 176 * grid,
        }
        if cls == "D":
            # 8 collocation arrays, 8 mortar arrays, integer/logical arrays,
            # and 6 coordinate arrays in UA/ua_data.f90:alloc_space.
            estimates["ua"] = 12752 * 514400 + 64 * 19134400
        for bench, size in estimates.items():
            result.append({"benchmark": bench.upper(), "class": cls,
                           "main_array_bytes": size, "main_array_gib": size / 1024 ** 3,
                           "kind": "Source-derived main arrays; excludes runtime, stacks and additional workspace",
                           "source": f"NPB3.4.2/NPB3.4-OMP/{bench.upper()}/"})
    return sorted(result, key=lambda r: (r["benchmark"], r["class"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=24)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    data = rows(args.threads)
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)
