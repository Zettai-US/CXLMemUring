"""Protect workload coverage and comparability in the combined NAS table."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_nas_class_w", ROOT / "scripts/export_nas_class_w.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.meta = {
            "argv": {"cpus": "0-3", "threads": 4, "memory_node": 0},
            "environment": {"OMP_NUM_THREADS": "4"}, "make_def": "test flags",
            "source_archive_sha256": "test source", "compiler": {"output": "test compiler"},
            "cpu": {"output": "Model name: test CPU\nCPU(s) scaling MHz: 70%"},
        }
        self.run = dict(benchmark="ep.W", trial=1, command=["/usr/bin/time"], perf={},
                        returncode=0, verified=True, timed_out=False, npb_kernel_seconds=.1,
                        class_reported="W", threads_reported=4, memory_node=0,
                        mops=123.0, max_rss_kib=8192)

    def dataset(self, name, meta=None, runs=None):
        path = self.root / name
        path.mkdir()
        (path / "metadata.json").write_text(json.dumps(meta or self.meta))
        (path / "runs.json").write_text(json.dumps(runs if runs is not None else [self.run]))
        return path

    def test_missing_benchmarks_are_explicit(self):
        _, rows = exporter.combine([self.dataset("one")])
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(row["status"] == "missing" for row in rows), 8)
        missing = next(row for row in rows if row["benchmark"] == "UA")
        self.assertIsNone(missing["median_kernel_ms"])
        self.assertIsNone(missing["actual_offloaded_regions"])
        measured = next(row for row in rows if row["benchmark"] == "EP")
        self.assertIsNone(measured["minimum_probe_anonymous_node_percent"])
        self.assertEqual(measured["probe_status"], "incomplete")

    def test_mixed_memory_placement_is_rejected(self):
        meta = copy.deepcopy(self.meta)
        meta["argv"]["memory_node"] = 1
        run = dict(self.run, benchmark="ua.W", memory_node=1)
        with self.assertRaisesRegex(ValueError, "Incompatible datasets"):
            exporter.combine([self.dataset("local"), self.dataset("remote", meta, [run])])

    def test_pmu_timing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "PMU-instrumented"):
            exporter.combine([self.dataset("pmu", runs=[dict(self.run, command=["perf"])])])

    def test_failed_verification_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid result"):
            exporter.combine([self.dataset("failed", runs=[dict(self.run, verified=False)])])

    def test_live_cpu_frequency_does_not_prevent_otherwise_matching_export(self):
        meta = copy.deepcopy(self.meta)
        meta["cpu"]["output"] = "Model name: test CPU\nCPU(s) scaling MHz: 98%"
        _, rows = exporter.combine([self.dataset("old"), self.dataset("new", meta, [dict(self.run, benchmark="ua.W")])])
        self.assertEqual(sum(row["status"] == "verified" for row in rows), 2)

    def test_complete_means_all_nine_workloads(self):
        runs = [dict(self.run, benchmark=benchmark + ".W") for benchmark in exporter.BENCHMARKS]
        report = exporter.export([self.dataset("all", runs=runs)], self.root / "out")
        self.assertTrue(report["complete"])
        self.assertEqual(report["completed_benchmarks"], 9)
        self.assertEqual(report["verified_trials"], 9)


if __name__ == "__main__":
    unittest.main()
