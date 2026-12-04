"""Checks for scientific counting and provenance, without running benchmarks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


analysis = module("analyze_nas_cpu_evidence")
collector = module("collect_nas_cpu_evidence")


class EvidenceTests(unittest.TestCase):
    def test_runtime_and_verification_are_separate(self):
        value = collector.parse_result("Time in seconds = 0.026162196\nVerification = UNSUCCESSFUL")
        self.assertFalse(value["verified"])
        self.assertEqual(value["npb_kernel_seconds"], 0.026162196)
        self.assertIsNone(collector.parse_result("")["npb_kernel_seconds"])

    def test_unavailable_counter_stays_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.csv"
            path.write_text("<not supported>;;cache-misses;0;0;;\n1000000;;instructions;9;100.00;;\n")
            counters = collector.parse_perf(path)
        self.assertIsNone(counters["cache-misses"]["count"])
        self.assertEqual(counters["instructions"]["count"], 1000000)

    def test_nested_phase_labels_are_preserved(self):
        rows = analysis.parse_phases("  resid : 0.014 (52.31%)\n --> mg-resid: 0.007 (26.23%)")
        self.assertEqual([r["phase"] for r in rows], ["resid", "--> mg-resid"])

    def test_mg_reference_counts_against_explicit_loop_enumeration(self):
        # Enumerate the source array references of one small resid/psinv call.
        # This checks polynomial counts without treating them as PMU loads.
        model = analysis.mg_model(3, 4)
        for row in model["calls"]:
            n = row["interior_side"]
            resid_reads = psinv_reads = writes = 0
            for _k in range(n):
                for _j in range(n):
                    for _i in range(n + 2):
                        resid_reads += 8
                        psinv_reads += 8
                        writes += 2
                    for _i in range(n):
                        resid_reads += 7
                        psinv_reads += 8
                        writes += 1
            self.assertEqual(row["resid_array_reads_per_call"], resid_reads)
            self.assertEqual(row["psinv_array_reads_per_call"], psinv_reads)
            self.assertEqual(row["array_writes_per_call"], writes)
        self.assertEqual(model["calls"][-1]["resid_calls"], 9)
        self.assertEqual(model["calls"][0]["resid_calls"], 0)

    def test_legacy_conflicts_and_bound_are_not_silently_corrected(self):
        audits, conversions, conflicts = analysis.audit_embedded(ROOT)
        ep = next(r for r in conflicts if r["benchmark"] == "ep")
        self.assertEqual((ep["plot_py_speedup"], ep["plot1_py_speedup"]), (1.73, 1.46))
        ep = next(r for r in conversions if r["benchmark"] == "ep")
        self.assertAlmostEqual(ep["minimum_affected_fraction_percent"], 31.506849, places=5)
        self.assertTrue(any(not r["agrees_within_rounding"] for r in audits))

    def test_missing_placement_is_not_zero_remote_pages(self):
        summaries, _ = analysis.summarize_runs(ROOT / "evidence/nas_cpu")
        small = next(r for r in summaries if r["benchmark"] == "mg.S")
        self.assertIsNone(small["probe_pages_on_requested_node_percent"])
        self.assertIsNone(small["measured_chain_length"])
        plain = [r for r in summaries if r["dataset"] == "plain_w"]
        self.assertEqual(len(plain), 8)
        self.assertTrue(all(not r["perf_enabled"] for r in plain))
        self.assertTrue(all(r["median_process_cycles"] is None for r in plain))


if __name__ == "__main__":
    unittest.main()
