"""Unit/contract tests. Run with ``python3 -m unittest discover -s tests -v``."""

import unittest

from pvlab import harness
from pvlab.analysis import classify_changes, solo_signatures, verify_signatures
from pvlab.config import (
    EAST_AZ,
    NORMALIZED_PEAK_TOLERANCE,
    PEAK_INDEX_TOLERANCE,
    WEST_AZ,
)
from pvlab.model import OrientationModel, train_by_orientation
from pvlab.runner import (
    Batch,
    predictions_match,
    run_batches_sharded,
    train_batch_single_process,
)
from pvlab.scenarios import (
    build_east_west_pair,
    build_field_dataset,
    twin_before_after,
)


class OrderInvarianceTests(unittest.TestCase):
    def test_order_invariance(self):
        result = harness.check_order_invariance()
        self.assertTrue(result.passed, result.detail)

    def test_shard_equivalence(self):
        result = harness.check_shard_equivalence()
        self.assertTrue(result.passed, result.detail)


class SeparateVsMixedTests(unittest.TestCase):
    def test_separate_vs_mixed(self):
        result = harness.check_separate_vs_mixed()
        self.assertTrue(result.passed, result.detail)

    def test_orientation_bins_are_distinct(self):
        ds = build_field_dataset()
        grouped = train_by_orientation(ds.rows(), ds.mapping())
        # Physical east roofs all land in east; west roof in west.
        self.assertIn("east", grouped)
        self.assertIn("west", grouped)


class TwinSlopeTests(unittest.TestCase):
    def test_label_vs_install(self):
        result = harness.check_label_vs_install()
        self.assertTrue(result.passed, result.detail)

    def test_verdicts_are_distinct(self):
        pairs = twin_before_after()
        before = {k: b for k, (b, _a) in pairs.items()}
        after = {k: a for k, (_b, a) in pairs.items()}
        verdicts = classify_changes(before, after)
        self.assertEqual(verdicts["canal_east"].kind, "input_mapping")
        self.assertEqual(verdicts["canal_west"].kind, "output_distribution")
        self.assertFalse(verdicts["canal_east"].physical_changed)
        self.assertTrue(verdicts["canal_west"].physical_changed)


class RestoreTests(unittest.TestCase):
    def test_restore_no_stale_orientation(self):
        result = harness.check_restore_no_stale_orientation()
        self.assertTrue(result.passed, result.detail)

    def test_restore_rejects_stale_mapping(self):
        ds = build_field_dataset()
        old = OrientationModel(ds.mapping())
        old.train(ds.rows())
        stale = old.snapshot()

        fresh = OrientationModel(
            {
                "ridge_east": EAST_AZ,
                "ridge_west": WEST_AZ,
                "canal_east": EAST_AZ,
                "canal_west": EAST_AZ,
            }
        )
        rejected = fresh.restore(stale)
        self.assertEqual(fresh.mapping["canal_east"], EAST_AZ)
        self.assertEqual(rejected, {"canal_east": WEST_AZ})


class SignatureTests(unittest.TestCase):
    def test_output_signatures(self):
        result = harness.check_output_signatures()
        self.assertTrue(result.passed, result.detail)

    def test_east_and_west_peak_ordering(self):
        ds = build_field_dataset()
        sigs = solo_signatures(ds)
        east_peak = sigs["ridge_east"].peak_index
        west_peak = sigs["ridge_west"].peak_index
        self.assertLess(east_peak, west_peak)


class ThroughputTests(unittest.TestCase):
    def test_throughput_budget(self):
        result = harness.check_throughput()
        self.assertTrue(result.passed, result.detail)


if __name__ == "__main__":
    unittest.main()
