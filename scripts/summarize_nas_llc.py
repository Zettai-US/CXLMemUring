#!/usr/bin/env python3
"""Refresh a readable NAS result table and a LaTeX table as full runs finish."""
import argparse
import json
from pathlib import Path
import time


def load(path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def alive(pid):
    if not pid:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def render(root, running):
    meta = load(root / "metadata.json", {})
    rows = load(root / "runs.json", [])
    current = load(root / "current.json", {})
    expected = meta.get("arguments", {}).get("benchmarks", [])
    repeats = meta.get("arguments", {}).get("repeats", 1)
    complete = current.get("status") == "complete"
    state = ("COMPLETE" if complete else "PARTIAL SNAPSHOT" if current.get("status") == "partial_snapshot"
             else "RUNNING" if running else "STOPPED BEFORE COMPLETION")
    lines = [f"NAS LLC measurements: {state}",
             f"Completed records: {len(rows)} / {len(expected) * repeats}",
             f"Current workload: {current.get('benchmark', 'none')}",
             "", "Scope: " + meta.get("scope", "Waiting for metadata"),
             "Ratio: 100 * sum(L3 misses) / sum(coherent L3 requests).",
             "SMT1 sibling-thread counts are retained separately in each llc.json.",
             "Idle controls are not subtracted. Other work on CPUs 0-23 can still contribute.",
             "", "Benchmark  Rep  Verified   L3 miss %  Peak RSS GiB  Idle access %  Idle miss %  Screen pass"]
    tex = ["% Scope: SMT0-origin coherent L3 request misses, standard NPB timed region.",
           "% A dagger marks a row that failed at least one publication screening check.",
           "% A screening pass is not proof of isolation or run-to-run reproducibility.",
           r"\begin{tabular}{llrrl}", r"Benchmark & Class & L3 miss (\%) & Peak RSS (GiB) & Screen \\",
           r"\hline"]
    def fmt(x, places=3):
        return f"{x:.{places}f}" if isinstance(x, (int, float)) else "--"
    for row in rows:
        lines.append(f"{row['benchmark']:9} {row['trial']:4} {str(row.get('verified')):9} "
                     f"{fmt(row.get('llc_miss_percent')):>10} {fmt(row.get('max_rss_gib')):>13} "
                     f"{fmt(row.get('background_access_percent')):>14} {fmt(row.get('background_miss_percent')):>12} "
                     f"{row.get('publication_candidate')}")
        if row.get("status") == "verified":
            bench, cls = row["benchmark"].split(".")
            mark = "pass" if row.get("publication_candidate") else r"review$^{\dagger}$"
            tex.append(f"{bench.upper()} & {cls} & {fmt(row.get('llc_miss_percent'))} & "
                       f"{fmt(row.get('max_rss_gib'))} & {mark} " + r"\\")
    tex.append(r"\end{tabular}")
    lines += ["", "Use stdout.txt to inspect standard NAS verification; llc.json contains raw per-CCX counts.",
              "Peak RSS is measured across the full process. NUMA placement is sampled during the timed region.",
              "Screen requires valid counters, verification/class/thread match, zero swap, >=99% CXL anonymous",
              "pages, and both idle estimates below 1%. Inspect flagged rows before using them in the paper.",
              f"Repetitions requested: {repeats}. One repetition does not establish run-to-run variability."]
    atomic_text(root / "summary.txt", "\n".join(lines) + "\n")
    atomic_text(root / "paper_table.tex", "\n".join(tex) + "\n")
    return complete


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--watch-pid", type=int)
    args = p.parse_args()
    while True:
        running = alive(args.watch_pid)
        if args.output.exists():
            complete = render(args.output, running)
            if complete or not running:
                break
        elif not running:
            raise SystemExit("Output directory does not exist")
        time.sleep(30)
