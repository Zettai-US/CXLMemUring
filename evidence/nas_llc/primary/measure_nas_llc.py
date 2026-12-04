#!/usr/bin/env python3
"""Verified, timer-scoped NPB L3 measurements on AMD Zen 4.

L3 requests are filtered to SMT0 on each core (CPUs 0-23 on this host); SMT1
counts are retained separately. Retain idle controls, never subtract them
silently, and flag substantial background traffic. Run workloads serially.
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
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
DEFAULT = "bt.D cg.D ft.D is.D lu.D mg.D sp.D ua.D ep.E".split()
# Conservative per-process caps, not measured RSS or working-set estimates.
CAPS = {"bt": 16, "cg": 22, "ft": 88, "is": 40, "lu": 14,
        "mg": 32, "sp": 17, "ua": 20, "ep": 2}


def capture(cmd):
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"command": cmd, "returncode": p.returncode, "output": p.stdout}


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def meminfo(path):
    return {k: int(v) * 1024 for k, v in re.findall(r"(\w+):\s+(\d+) kB", path.read_text())}


def counters(path):
    raw = json.loads(path.read_text())
    ccx = raw["ccx"]
    accesses = sum(c["accesses"] for c in ccx)
    misses = sum(c["misses"] for c in ccx)
    valid = bool(ccx) and all(c["enabled_ns"] > 0 and
                             c["running_ns"] / c["enabled_ns"] >= .99 for c in ccx)
    valid = valid and 0 <= misses <= accesses and accesses > 0 and raw["seconds"] > 0
    return {"accesses": accesses, "misses": misses, "seconds": raw["seconds"],
            "smt1_accesses": sum(c.get("smt1_accesses", 0) for c in ccx),
            "smt1_misses": sum(c.get("smt1_misses", 0) for c in ccx),
            "llc_miss_percent": 100 * misses / accesses if valid else None,
            "valid_counters": valid, "raw": raw}


def child_pids(pid):
    result = [pid]
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return result
    for child in children:
        result.extend(child_pids(int(child)))
    return result


def placement(pid, binary):
    for child in child_pids(pid):
        try:
            if Path(f"/proc/{child}/exe").resolve() != binary:
                continue
            status = Path(f"/proc/{child}/status").read_text()
            maps = Path(f"/proc/{child}/numa_maps").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        values = {k: int(v) for k, v in re.findall(r"(Vm\w+):\s+(\d+) kB", status)}
        pages = {}
        for line in maps.splitlines():
            if "anon=" not in line or "file=" in line:
                continue
            for node, n in re.findall(r"\bN(\d+)=(\d+)", line):
                pages[node] = pages.get(node, 0) + int(n)
        return {"monotonic": time.monotonic(), "pid": child, **values,
                "anonymous_pages_by_node": pages, "numa_maps": maps,
                "status": status}
    return None


def verify_output(text, name, threads):
    def value(pattern):
        m = re.search(pattern, text)
        return m[1] if m else None
    cls = value(r"Class\s*=\s*(\w+)")
    nthreads = value(r"Total threads\s*=\s*(\d+)")
    verified = bool(re.search(r"Verification\s*=\s*SUCCESSFUL", text, re.I))
    return {"verified": verified, "reported_class": cls, "reported_threads": nthreads,
            "configuration_matches": cls == name.split(".")[1] and nthreads == str(threads),
            "npb_seconds": value(r"Time in seconds\s*=\s*([\d.]+)")}


def summarize(output, rows):
    write_json(output / "runs.json", rows)
    fields = ["benchmark", "trial", "status", "verified", "llc_miss_percent",
              "accesses", "misses", "seconds", "max_rss_gib", "max_swap_kib",
              "background_access_percent", "background_miss_percent",
              "minimum_cxl_anonymous_percent", "publication_candidate"]
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/nas-llc")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--benchmarks", nargs="+", default=DEFAULT)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--cpus", default="0-23")
    p.add_argument("--node", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--idle-seconds", type=float, default=5)
    p.add_argument("--sample-seconds", type=float, default=10,
                   help="NUMA-map sampling period; scans page tables, so keep sparse for large inputs")
    p.add_argument("--timeout-hours", type=float, default=24)
    args = p.parse_args()
    args.build = args.build.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        p.error("Output exists; choose a new directory to preserve evidence")
    if min(args.threads, args.repeats, args.idle_seconds, args.timeout_hours, args.sample_seconds) <= 0:
        p.error("Thread/repeat/time settings must be positive")
    cpuinfo = Path("/proc/cpuinfo").read_text()
    if not re.search(r"cpu family\s*:\s*25\b", cpuinfo) or "AuthenticAMD" not in cpuinfo:
        p.error("This event encoding is qualified for AMD Family 19h / Zen 4 only")
    smt0_cpus = []
    for block in cpuinfo.split("\n\n"):
        values = dict((k.strip(), v.strip()) for k, v in
                      (line.split(":", 1) for line in block.splitlines() if ":" in line))
        if "processor" in values and int(values.get("apicid", "-1")) % 2 == 0:
            smt0_cpus.append(int(values["processor"]))
    if args.cpus != "0-23" or args.threads != 24 or smt0_cpus != list(range(24)):
        p.error("SMT0 filtering is qualified for this host's 24 threads on CPUs 0-23 only")
    if not Path("/sys/bus/event_source/devices/amd_l3").exists():
        p.error("amd_l3 PMU absent; load amd_uncore before running")
    source = args.build / "NPB3.4.2/NPB3.4-OMP"
    for name in args.benchmarks:
        if not re.fullmatch(r"(bt|cg|ep|ft|is|lu|mg|sp|ua)\.[SWABCDE]", name):
            p.error(f"Unsupported benchmark: {name}")
        if name.endswith(".E") and not name.startswith("ep."):
            p.error(f"{name} exceeds the qualified memory plan; do not launch blindly")
        if not (source / "bin" / (name + ".x")).exists():
            p.error(f"Missing binary: {name}")
    args.output.mkdir(parents=True)
    for filename in ("measure_nas_llc.py", "nas_llc_hook.c", "build_nas_llc.sh", "nas_memory_plan.py"):
        shutil.copy2(ROOT / "scripts" / filename, args.output / filename)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="close", OMP_PLACES="cores", OMP_STACKSIZE="64M",
               OMP_WAIT_POLICY="PASSIVE", GFORTRAN_UNBUFFERED_ALL="y", LC_ALL="C")
    for k in ("GOMP_CPU_AFFINITY", "NPB_TIMER_FLAG", "LD_PRELOAD"):
        env.pop(k, None)
    metadata = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "lscpu": capture(["lscpu"]), "numa": capture(["numactl", "-H"]),
                "kernel": capture(["uname", "-a"]), "compiler": capture(["gfortran", "--version"]),
                "processes_before": capture(["ps", "-eo", "pid,comm,pcpu,pmem", "--sort=-pcpu"]),
                "make_def": (source / "config/make.def").read_text(),
                "archive_sha256": sha(args.build / "NPB3.4.2.tar.gz"),
                "collector_sha256": sha(Path(__file__)),
                "hook_sha256": sha(ROOT / "scripts/nas_llc_hook.c"),
                "binary_sha256": {n: sha(source / "bin" / (n + ".x")) for n in args.benchmarks},
                "environment": {k: v for k, v in env.items() if k.startswith("OMP_")},
                "scope": "SMT0-origin coherent L3 request miss ratio during standard NPB timed region; CPUs 0-23",
                "caveat": "Includes any other work on CPUs 0-23; not retired demand-load miss rate. No idle subtraction.",
                "roi": "CG/MG timer 2; IS timer 0; others timer 1; skip LU warmup's first timer 1"}
    write_json(args.output / "metadata.json", metadata)
    rows = []
    for trial in range(1, args.repeats + 1):
        for name in args.benchmarks:
            bench, cls = name.split(".")
            directory = args.output / f"{name}.r{trial}"
            directory.mkdir()
            binary = (source / "bin" / f"{name}.x").resolve()
            cap_gib = CAPS[bench] if cls in "DE" else max(4, CAPS[bench] // 4)
            node_path = Path(f"/sys/devices/system/node/node{args.node}/meminfo")
            node = meminfo(node_path)
            (directory / "node_before.txt").write_text(node_path.read_text())
            # Exclude shmem from reclaimable cache; also retain four GiB headroom.
            node_budget = (node["MemFree"] + max(0, node.get("FilePages", 0) - node.get("Shmem", 0))
                           + node.get("SReclaimable", 0))
            available = min(meminfo(Path("/proc/meminfo"))["MemAvailable"], node_budget)
            if available < (cap_gib + 4) * GIB:
                raise SystemExit(f"Insufficient free/reclaimable memory for {name}: {available/GIB:.1f} GiB")
            cgroup = Path("/sys/fs/cgroup") / f"nas-llc-{os.getpid()}-{bench}-{trial}"
            cgroup.mkdir()
            (cgroup / "memory.max").write_text(str(cap_gib * GIB))
            (cgroup / "memory.swap.max").write_text("0")
            (cgroup / "memory.oom.group").write_text("1")
            print(f"START {name} repeat {trial}; cap={cap_gib} GiB", flush=True)
            idle_before = directory / "idle_before.json"
            subprocess.run([str(args.build / "l3_idle"), str(idle_before), str(args.idle_seconds)], check=True)
            roi = directory / "llc.json"
            runenv = dict(env, NPB_LLC_OUTPUT=str(roi),
                          NPB_LLC_TIMER=str(2 if bench in ("cg", "mg") else 0 if bench == "is" else 1),
                          NPB_LLC_SKIP="1" if bench == "lu" else "0")
            cmd = ["/usr/bin/time", "-f", "max_rss_kib=%M\nelapsed_seconds=%e\nexit_status=%x",
                   "-o", str(directory / "time.txt"), "numactl", f"--physcpubind={args.cpus}",
                   f"--membind={args.node}", str(binary)]

            def join_cgroup():
                (cgroup / "cgroup.procs").write_text(str(os.getpid()))

            start = time.monotonic()
            samples = []
            reason = None
            with (directory / "stdout.txt").open("w") as log, (directory / "placement.jsonl").open("w") as snapshots:
                proc = subprocess.Popen(cmd, cwd=directory, env=runenv, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True,
                                        preexec_fn=join_cgroup)
                write_json(args.output / "current.json", {"benchmark": name, "trial": trial,
                           "pid": proc.pid, "command": cmd, "started_monotonic": start})
                try:
                    while proc.poll() is None:
                        s = placement(proc.pid, binary)
                        if s:
                            s["in_roi"] = Path(str(roi) + ".started").exists() and not roi.exists()
                            snapshots.write(json.dumps(s) + "\n")
                            snapshots.flush()
                            samples.append({k: v for k, v in s.items() if k not in ("numa_maps", "status")})
                        if time.monotonic() - start > args.timeout_hours * 3600:
                            reason = "timeout"
                        if meminfo(Path("/proc/meminfo"))["MemAvailable"] < 4 * GIB:
                            reason = "host_memory_pressure"
                        if reason:
                            os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                            break
                        time.sleep(args.sample_seconds)
                    proc.wait()
                except BaseException:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    raise
            cginfo = {p.name: p.read_text() for p in [cgroup / "memory.events", cgroup / "memory.peak"]}
            write_json(directory / "cgroup.json", cginfo)
            cgroup.rmdir()
            idle_after = directory / "idle_after.json"
            subprocess.run([str(args.build / "l3_idle"), str(idle_after), str(args.idle_seconds)], check=True)
            row = {"benchmark": name, "trial": trial, "exit_code": proc.returncode,
                   "failure_reason": reason, "command": cmd, "elapsed_seconds": time.monotonic() - start}
            row.update(verify_output((directory / "stdout.txt").read_text(), name, args.threads))
            row["max_swap_kib"] = max((s.get("VmSwap", 0) for s in samples), default=0)
            time_file = directory / "time.txt"
            rss = re.search(r"max_rss_kib=(\d+)", time_file.read_text() if time_file.exists() else "")
            row["max_rss_gib"] = int(rss[1]) / 1024 ** 2 if rss else None
            shares = []
            for s in samples:
                pages = s["anonymous_pages_by_node"]
                if s["in_roi"] and sum(pages.values()):
                    shares.append(100 * pages.get(str(args.node), 0) / sum(pages.values()))
            row["minimum_cxl_anonymous_percent"] = min(shares) if shares else None
            if roi.exists():
                c = counters(roi)
                row.update({k: v for k, v in c.items() if k != "raw"})
                idle = [counters(idle_before), counters(idle_after)]
                for event in ("accesses", "misses"):
                    rate = row[event] / row["seconds"]
                    key = "background_access_percent" if event == "accesses" else "background_miss_percent"
                    row[key] = 100 * max(i[event] / i["seconds"] for i in idle) / rate if rate else None
            row["status"] = "verified" if (proc.returncode == 0 and row["verified"] and
                                row["configuration_matches"] and row.get("valid_counters")) else "failed"
            row["publication_candidate"] = bool(row["status"] == "verified" and row["max_swap_kib"] == 0 and
                        row["minimum_cxl_anonymous_percent"] is not None and
                        row["minimum_cxl_anonymous_percent"] >= 99 and
                        row.get("background_access_percent", 100) < 1 and
                        row.get("background_miss_percent", 100) < 1)
            rows.append(row)
            write_json(directory / "result.json", row)
            summarize(args.output, rows)
            print(f"DONE {name}: {row['status']}, L3 miss={row.get('llc_miss_percent')}, RSS={row['max_rss_gib']} GiB", flush=True)
            if row["status"] != "verified":
                raise SystemExit(f"Failed run: {directory}")
    write_json(args.output / "current.json", {"status": "complete", "runs": len(rows)})
    print(f"COMPLETE: {args.output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
