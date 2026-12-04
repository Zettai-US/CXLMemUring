#!/usr/bin/env python3
"""Export source-backed NAS LLC figures; missing results are never zero bars.

Use --watch-pid to refresh only when completed results or run status change.
PNG is for preview; PDF and SVG retain vector text/geometry for the paper.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ORDER = "bt cg ep ft is lu mg sp ua".split()


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def prepare(source):
    meta = read_json(source / "metadata.json", {})
    runs = read_json(source / "runs.json", [])
    current = read_json(source / "current.json", {})
    names = meta.get("arguments", {}).get("benchmarks", [])
    if not names:
        raise ValueError("Missing benchmark list in metadata.json")
    names = sorted(names, key=lambda n: (ORDER.index(n.split(".")[0]), n))
    data = []
    for name in names:
        completed = [r for r in runs if r["benchmark"] == name and r.get("status") == "verified"]
        row = dict(benchmark=name, repeats=len(completed), llc_miss_percent=None,
                   minimum_percent=None, maximum_percent=None, review_required=False,
                   status="running" if current.get("benchmark") == name else "pending")
        if completed:
            for r in completed:
                if not (r.get("verified") and r.get("valid_counters") and r["accesses"] > 0
                        and 0 <= r["misses"] <= r["accesses"]):
                    raise ValueError(f"Invalid verified counter row: {name}")
            accesses = sum(r["accesses"] for r in completed)
            misses = sum(r["misses"] for r in completed)
            values = [100 * r["misses"] / r["accesses"] for r in completed]
            value = 100 * misses / accesses
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite ratio: {name}")
            row.update(llc_miss_percent=value, minimum_percent=min(values), maximum_percent=max(values),
                       review_required=not all(r.get("publication_candidate") for r in completed),
                       status="verified")
        elif any(r["benchmark"] == name and r.get("status") == "failed" for r in runs):
            row["status"] = "failed"
        data.append(row)
    return meta, current, data


def render(source, output):
    meta, current, data = prepare(source)
    output.mkdir(parents=True, exist_ok=True)
    done = sum(r["status"] == "verified" for r in data)
    args = meta.get("arguments", {})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "hatch.linewidth": 0.5})
    fig, ax = plt.subplots(figsize=(8.7, 6.5))
    fig.subplots_adjust(left=.15, right=.94, top=.80, bottom=.22)
    dark, blue, amber = "#202D3A", "#3479A8", "#D5993E"
    fig.text(.15, .945, "NAS LLC request miss rate", fontsize=20, weight="bold", color=dark)
    fig.text(.15, .899,
             f"{done}/{len(data)} workloads complete  ·  {args.get('threads', '?')} physical cores  ·  CXL node {args.get('node', '?')}",
             fontsize=11, color="#5C6874")
    is_snapshot = current.get("status") == "partial_snapshot"
    for y, row in enumerate(data):
        value = row["llc_miss_percent"]
        if value is None:
            label = "Pending" if is_snapshot else row["status"].capitalize()
            ax.text(1, y, label, va="center", color="#85909B", fontsize=10, style="italic")
            continue
        color = amber if row["review_required"] else blue
        ax.barh(y, value, height=.58, color=color, edgecolor="#805B23" if row["review_required"] else blue,
                linewidth=.5, hatch="///" if row["review_required"] else None, zorder=3)
        if row["repeats"] > 1:
            ax.errorbar(value, y, xerr=[[value-row["minimum_percent"]], [row["maximum_percent"]-value]],
                        fmt="none", capsize=3, color=dark, linewidth=1, zorder=4)
        if value > 87:
            ax.text(value-1.5, y, f"{value:.1f}%", ha="right", va="center", fontsize=11, weight="bold",
                    color=dark, bbox=dict(facecolor=color, edgecolor="none", pad=1.5), zorder=5)
        else:
            ax.text(value+1.5, y, f"{value:.1f}%", ha="left", va="center", fontsize=11, weight="bold", color=dark)
    ax.set_yticks(range(len(data)), [r["benchmark"].upper().replace(".", " · ") for r in data])
    ax.set_ylim(len(data) - .4, -.6)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("L3 misses / coherent L3 requests (%)", labelpad=12)
    ax.grid(axis="x", color="#E7EBEF", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#CED5DB")
    ax.tick_params(axis="y", length=0, pad=12, labelcolor=dark)
    ax.tick_params(axis="x", length=0, pad=7, labelcolor="#5C6874")
    legend = []
    if any(r["status"] == "verified" and not r["review_required"] for r in data):
        legend.append(Patch(facecolor=blue, label="Verified; screening passed"))
    if any(r["review_required"] for r in data):
        legend.append(Patch(facecolor=amber, edgecolor="#805B23", hatch="///", linewidth=.5,
                            label="Verified; background / quality review required"))
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.14, .865), frameon=False, fontsize=10)
    one = all(r["repeats"] <= 1 for r in data)
    note = "One full verified run per completed workload; no uncertainty estimate." if one else \
           "Bars pool request counts; whiskers show the observed range across repeated runs."
    fig.text(.15, .104, "SMT0-origin requests during the standard NPB timed region; idle traffic is not subtracted.",
             fontsize=9, color="#5C6874")
    fig.text(.15, .077, note, fontsize=9, color="#5C6874")
    fig.text(.15, .050, "Pending workloads have no bar. Hatched results require review before publication.",
             fontsize=9, color="#5C6874")
    for extension in ("png", "pdf", "svg"):
        target = output / f"nas_llc_miss_rate.{extension}"
        tmp = target.with_suffix("." + extension + ".tmp")
        fig.savefig(tmp, format=extension, dpi=200, facecolor="white")
        tmp.replace(target)
    plt.close(fig)
    with (output / "figure_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    provenance = {"source": str(source), "runs_sha256": hashlib.sha256((source / "runs.json").read_bytes()).hexdigest(),
                  "completed_workloads": done, "expected_workloads": len(data),
                  "aggregation": "sum(misses)/sum(accesses); not mean of per-CCX percentages",
                  "pending": [r["benchmark"] for r in data if r["llc_miss_percent"] is None]}
    (output / "figure_source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Rendered {done}/{len(data)} workloads: {output}", flush=True)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--watch-pid", type=int)
    args = p.parse_args()
    source = args.source.resolve()
    output = (args.output or source / "figures").resolve()
    previous = None
    while True:
        signature = tuple((source / n).read_bytes() if (source / n).exists() else b""
                          for n in ("runs.json", "current.json"))
        if signature != previous:
            render(source, output)
            previous = signature
        if not args.watch_pid or not alive(args.watch_pid):
            break
        time.sleep(30)
