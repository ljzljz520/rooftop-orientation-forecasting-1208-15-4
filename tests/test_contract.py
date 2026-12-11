"""Unit/contract tests. Run with ``python3 -m unittest discover -s tests -v``."""

import unittest

from pvlab import harness
from pvlab.analysis import classify_changes, solo_signatures, verify_signatures
from pvlab.config import (
    CLEAN_CREWS,
    CLEAN_DURATION_SLOTS,
    CLEAN_REPLAY_DAYS,
    CLEAN_REPLAY_RESCHEDULES,
    EAST_AZ,
    NORMALIZED_PEAK_TOLERANCE,
    PEAK_INDEX_TOLERANCE,
    SEED,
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
    build_cleaning_dataset,
    build_east_west_pair,
    build_field_dataset,
    twin_before_after,
)
from pvlab.schedule import (
    ReplayRecord,
    actual_outage_kwh,
    crew_conflicts,
    jobs_from_specs,
    loss_curves_sharded,
    loss_curves_solo,
    schedule_fleet,
    shard_jobs_by_orientation,
    simulate_replay,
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


class CleaningScheduleTests(unittest.TestCase):
    def setUp(self):
        self.ds = build_cleaning_dataset()
        self.model = OrientationModel(self.ds.mapping())
        self.model.train(self.ds.rows())
        self.jobs = jobs_from_specs(self.ds.specs)

    def test_same_name_split(self):
        result = harness.check_clean_same_name_split()
        self.assertTrue(result.passed, result.detail)

    def test_same_name_roofs_never_share_a_trip(self):
        losses = loss_curves_solo(self.jobs, self.model)
        schedule = schedule_fleet(self.jobs, self.model, losses, CLEAN_CREWS)
        trips = schedule.trips()
        # All three sites carry identically named east/west slopes.
        self.assertEqual(len(trips), 2 * len({j.site for j in self.jobs}))
        for key, members in trips.items():
            self.assertEqual(len({a.orientation for a in members}), 1, key)
            self.assertEqual(len({a.site for a in members}), 1, key)

    def test_low_loss_windows_preferred(self):
        # One roof, one crew: dispatch must land on the roof's own
        # lowest-generation window.
        job = [j for j in self.jobs if j.roof_id == "harbor_east"]
        losses = loss_curves_solo(job, self.model)
        schedule = schedule_fleet(job, self.model, losses, ("crew_a",))
        chosen = schedule.by_roof()["harbor_east"]
        curve = losses["harbor_east"]
        best = min(
            range(len(curve) - CLEAN_DURATION_SLOTS + 1),
            key=lambda s: sum(curve[s : s + CLEAN_DURATION_SLOTS]),
        )
        self.assertEqual(chosen.start_slot, best)

    def test_crew_never_double_booked_by_dispatcher(self):
        losses = loss_curves_solo(self.jobs, self.model)
        schedule = schedule_fleet(self.jobs, self.model, losses, CLEAN_CREWS)
        for crew in CLEAN_CREWS:
            slots = sorted(
                (a.start_slot, a.end_slot)
                for a in schedule.assignments
                if a.crew_id == crew
            )
            for (_, prev_end), (next_start, _) in zip(slots, slots[1:]):
                self.assertLessEqual(prev_end, next_start, crew)


class CleaningShardSwapTests(unittest.TestCase):
    def setUp(self):
        self.ds = build_cleaning_dataset()
        self.model = OrientationModel(self.ds.mapping())
        self.model.train(self.ds.rows())
        self.jobs = jobs_from_specs(self.ds.specs)

    def test_shard_swap_consistency(self):
        result = harness.check_clean_shard_swap()
        self.assertTrue(result.passed, result.detail)

    def test_swapped_shards_match_solo_bit_for_bit(self):
        solo = loss_curves_solo(self.jobs, self.model)
        groups = shard_jobs_by_orientation(self.jobs, self.model)
        swapped = loss_curves_sharded(
            [groups["west"], groups["east"]], self.model, workers=2
        )
        for roof_id, curve in solo.items():
            self.assertEqual(curve, swapped[roof_id], roof_id)

    def test_identical_losses_identical_windows(self):
        solo = loss_curves_solo(self.jobs, self.model)
        groups = shard_jobs_by_orientation(self.jobs, self.model)
        swapped = loss_curves_sharded(
            [groups["west"], groups["east"]], self.model, workers=2
        )
        a = schedule_fleet(self.jobs, self.model, solo, CLEAN_CREWS)
        b = schedule_fleet(self.jobs, self.model, swapped, CLEAN_CREWS)
        self.assertEqual(a.assignments, b.assignments)


class CleaningReplayTests(unittest.TestCase):
    def setUp(self):
        self.ds = build_cleaning_dataset()
        self.model = OrientationModel(self.ds.mapping())
        self.model.train(self.ds.rows())
        self.jobs = jobs_from_specs(self.ds.specs)
        self.records = simulate_replay(
            self.model,
            self.jobs,
            self.ds.specs,
            CLEAN_CREWS,
            days=CLEAN_REPLAY_DAYS,
            reschedules=CLEAN_REPLAY_RESCHEDULES,
            seed=SEED,
        )

    def test_replay_no_double_booking(self):
        result = harness.check_clean_replay()
        self.assertTrue(result.passed, result.detail)

    def test_replay_log_matches_ground_truth(self):
        self.assertEqual(len(self.records), 30)
        rescheduled = [r for r in self.records if r.rescheduled]
        self.assertEqual(len(rescheduled), 4)
        for r in self.records:
            truth = actual_outage_kwh(
                self.ds.specs[r.roof_id], r.actual_start, r.duration_slots
            )
            self.assertAlmostEqual(r.actual_outage_kwh, truth, places=12)
        self.assertEqual(crew_conflicts(self.records), [])

    def test_double_booking_is_caught(self):
        # The verifier must not be vacuous: a fabricated overlap is flagged.
        a = ReplayRecord("x", 0, "harbor_east", "crew_a", 10, 10, 4, 1.0)
        b = ReplayRecord("y", 0, "harbor_west", "crew_a", 12, 12, 4, 1.0)
        c = ReplayRecord("z", 0, "delta_east", "crew_a", 16, 16, 4, 1.0)
        self.assertEqual(crew_conflicts([a, b, c]), [("x", "y")])
        # Different crews may legitimately overlap in time.
        d = ReplayRecord("w", 0, "delta_west", "crew_b", 11, 11, 4, 1.0)
        self.assertEqual(crew_conflicts([a, d]), [])


class CleaningThroughputTests(unittest.TestCase):
    def test_scoring_throughput(self):
        result = harness.check_clean_scoring_throughput()
        self.assertTrue(result.passed, result.detail)


if __name__ == "__main__":
    unittest.main()
