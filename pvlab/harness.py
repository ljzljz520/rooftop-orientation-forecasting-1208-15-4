"""Verification harness tying every contract check together.

Each public ``check_*`` returns a small structured result; ``run_all`` runs the
lot and raises on any violation.  The harness is deliberately free of a test
framework so it can run under plain ``python -m pvlab.harness`` as well.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Sequence

from .analysis import (
    classify_changes,
    measured_signature_for,
    signatures_within_tolerance,
    solo_signatures,
    verify_signatures,
)
from .config import (
    BENCH_BATCHES,
    BENCH_BATCH_SIZE,
    BENCH_BUDGET_SECONDS,
    BENCH_WORKERS,
    CLEAN_BENCH_BUDGET_SECONDS,
    CLEAN_BENCH_ROOFS,
    CLEAN_BENCH_WINDOWS,
    CLEAN_BENCH_WORKERS,
    CLEAN_CREWS,
    CLEAN_DURATION_SLOTS,
    CLEAN_KWH_TOLERANCE,
    CLEAN_REPLAY_DAYS,
    CLEAN_REPLAY_LOG_TOLERANCE,
    CLEAN_REPLAY_MODEL_TOLERANCE_KWH,
    CLEAN_REPLAY_RECORDS,
    CLEAN_REPLAY_RESCHEDULES,
    EAST_AZ,
    NORMALIZED_PEAK_TOLERANCE,
    PEAK_INDEX_TOLERANCE,
    SEED,
    WEST_AZ,
)
from .model import OrientationModel, TrainingRow
from .runner import (
    Batch,
    predictions_match,
    run_batches_sharded,
    train_batch_single_process,
)
from .scenarios import (
    build_cleaning_dataset,
    build_east_west_pair,
    build_field_dataset,
    twin_before_after,
)
from .schedule import (
    RoofJob,
    actual_outage_kwh,
    crew_conflicts,
    greedy_optimality_violations,
    jobs_from_specs,
    loss_curves_sharded,
    loss_curves_solo,
    planned_crew_conflicts,
    schedule_fleet,
    score_windows,
    shard_jobs_by_orientation,
    simulate_replay,
    split_round_robin,
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _batch(rows: Sequence[TrainingRow], batch_id: int = 0) -> Batch:
    return Batch(batch_id=batch_id, rows=tuple(rows))


# ---------------------------------------------------------------------------
# 1. Order invariance against a single global batch.
# ---------------------------------------------------------------------------
def check_order_invariance(
    *,
    workers: int = BENCH_WORKERS,
    replicas: int = 3,
) -> CheckResult:
    """Swap row order inside one global batch, train in shards, compare to the
    single-process result for that same batch."""
    east0, west0 = build_east_west_pair()

    rows: list[TrainingRow] = []
    mapping: dict[str, float] = {}
    for k in range(replicas):
        for src, az in ((east0, EAST_AZ), (west0, WEST_AZ)):
            roof_id = f"{src.roof_id}_r{k}"
            rows.append(
                TrainingRow(
                    roof_id=roof_id,
                    target=src.target,
                    capacity=src.capacity,
                )
            )
            mapping[roof_id] = az

    ref = train_batch_single_process(_batch(rows), mapping)

    worst_idx = 0
    worst_peak = 0.0
    for seed in range(8):
        perm = rows[:]
        random.Random(SEED + seed).shuffle(perm)
        candidate = run_batches_sharded(
            [_batch(perm)], mapping, workers=workers, shards_per_batch=workers
        )[0]
        for d_idx, d_peak in predictions_match(ref, candidate).values():
            worst_idx = max(worst_idx, d_idx)
            worst_peak = max(worst_peak, d_peak)

    passed = (
        worst_idx <= PEAK_INDEX_TOLERANCE
        and worst_peak < NORMALIZED_PEAK_TOLERANCE
    )
    return CheckResult(
        "order_invariance",
        passed,
        f"max |d_peak_index|={worst_idx}, max d_norm_peak={worst_peak:.2e}",
    )


# ---------------------------------------------------------------------------
# 2. Shard-parallel == single-process for the same global batch.
# ---------------------------------------------------------------------------
def check_shard_equivalence(
    *,
    workers: int = BENCH_WORKERS,
    shards: int = 4,
) -> CheckResult:
    ds = build_field_dataset()
    batch = _batch(ds.rows())
    mapping = ds.mapping()

    ref = train_batch_single_process(batch, mapping)
    sharded = run_batches_sharded(
        [batch], mapping, workers=workers, shards_per_batch=shards
    )[batch.batch_id]

    worst_idx = 0
    worst_peak = 0.0
    for d_idx, d_peak in predictions_match(ref, sharded).values():
        worst_idx = max(worst_idx, d_idx)
        worst_peak = max(worst_peak, d_peak)

    passed = (
        worst_idx <= PEAK_INDEX_TOLERANCE
        and worst_peak < NORMALIZED_PEAK_TOLERANCE
    )
    return CheckResult(
        "shard_equivalence",
        passed,
        f"max |d_peak_index|={worst_idx}, max d_norm_peak={worst_peak:.2e}",
    )


# ---------------------------------------------------------------------------
# 3. Separate vs mixed training for the east and west peaks.
# ---------------------------------------------------------------------------
def check_separate_vs_mixed() -> CheckResult:
    east, west = build_east_west_pair()
    mapping = {east.roof_id: EAST_AZ, west.roof_id: WEST_AZ}

    solo_east = train_batch_single_process(_batch([east]), mapping)[east.roof_id]
    solo_west = train_batch_single_process(_batch([west]), mapping)[west.roof_id]
    mixed = train_batch_single_process(_batch([east, west]), mapping)

    worst_idx = max(
        abs(mixed[east.roof_id].peak_index - solo_east.peak_index),
        abs(mixed[west.roof_id].peak_index - solo_west.peak_index),
    )
    worst_peak = max(
        abs(mixed[east.roof_id].normalized_peak - solo_east.normalized_peak),
        abs(mixed[west.roof_id].normalized_peak - solo_west.normalized_peak),
    )
    passed = (
        worst_idx <= PEAK_INDEX_TOLERANCE
        and worst_peak < NORMALIZED_PEAK_TOLERANCE
    )
    return CheckResult(
        "separate_vs_mixed",
        passed,
        f"max |d_peak_index|={worst_idx}, max d_norm_peak={worst_peak:.2e}",
    )


# ---------------------------------------------------------------------------
# 4. Label flip vs physical re-install.
# ---------------------------------------------------------------------------
def check_label_vs_install() -> CheckResult:
    pairs = twin_before_after()
    before = {k: b for k, (b, _a) in pairs.items()}
    after = {k: a for k, (_b, a) in pairs.items()}
    verdicts = classify_changes(before, after)

    mapping_only = verdicts["canal_east"]
    real_move = verdicts["canal_west"]
    passed = (
        mapping_only.kind == "input_mapping"
        and mapping_only.mapping_changed
        and not mapping_only.physical_changed
        and real_move.kind == "output_distribution"
        and real_move.physical_changed
    )
    detail = (
        f"canal_east={mapping_only.kind}(d={mapping_only.distribution_distance:.3f}), "
        f"canal_west={real_move.kind}(d={real_move.distribution_distance:.3f})"
    )
    return CheckResult("label_vs_install", passed, detail)


# ---------------------------------------------------------------------------
# 5. Restore must not resurrect a stale roof orientation.
# ---------------------------------------------------------------------------
def check_restore_no_stale_orientation() -> CheckResult:
    ds = build_field_dataset()
    mapping = ds.mapping()
    old_model = OrientationModel(mapping)
    old_model.train(ds.rows())
    stale = old_model.snapshot()  # contains canal_east -> west label

    fresh = OrientationModel(
        {
            "ridge_east": EAST_AZ,
            "ridge_west": WEST_AZ,
            "canal_east": EAST_AZ,   # corrected after the snapshot was taken
            "canal_west": EAST_AZ,
        }
    )
    rejected = fresh.restore(stale)

    leaked = fresh.mapping["canal_east"] != EAST_AZ
    # Only the roof whose live orientation disagrees with the snapshot may be
    # rejected; weights still restore for every roof.
    passed = (not leaked) and rejected == {"canal_east": WEST_AZ}
    return CheckResult(
        "restore_no_stale_orientation",
        passed,
        f"restored canal_east={fresh.mapping.get('canal_east')}, rejected={sorted(rejected)}",
    )


# ---------------------------------------------------------------------------
# 6. Output signatures against solo training using both shading curves.
# ---------------------------------------------------------------------------
def check_output_signatures() -> CheckResult:
    ds = build_field_dataset()
    signatures = solo_signatures(ds)
    expected = {}
    for roof_id, spec in ds.specs.items():
        idx, norm_peak = measured_signature_for(spec.physical_azimuth, spec.shading)
        expected[roof_id] = type(signatures[roof_id])(
            roof_id=roof_id,
            orientation="east" if spec.physical_azimuth < 180 else "west",
            peak_index=idx,
            normalized_peak=norm_peak,
        )
    problems = verify_signatures(signatures, expected)
    passed = signatures_within_tolerance(problems)
    worst = max(problems.values(), key=lambda p: (p[0], p[1]))
    return CheckResult(
        "output_signatures",
        passed,
        f"worst |d_peak_index|={worst[0]}, worst d_norm_peak={worst[1]:.2e}",
    )


# ---------------------------------------------------------------------------
# 7. Throughput: N global batches within the budget on the allowed cores.
# ---------------------------------------------------------------------------
def check_throughput(
    *,
    batches: int = BENCH_BATCHES,
    workers: int = BENCH_WORKERS,
    budget: float = BENCH_BUDGET_SECONDS,
    batch_size: int = BENCH_BATCH_SIZE,
) -> CheckResult:
    ds = build_field_dataset()
    base_rows = ds.rows()
    mapping = ds.mapping()

    rng = random.Random(SEED)
    pooled: list[TrainingRow] = []
    for i in range(batches):
        batch_rows = [base_rows[rng.randrange(len(base_rows))] for _ in range(batch_size)]
        # Give every row a unique id so shards can partition cleanly.
        uniq = [
            TrainingRow(
                roof_id=f"{r.roof_id}#{i}_{j}",
                target=r.target,
                capacity=r.capacity,
            )
            for j, r in enumerate(batch_rows)
        ]
        pooled.extend(uniq)

    batch_mapping = dict(mapping)
    for row in pooled:
        batch_mapping[row.roof_id] = mapping[row.roof_id.split("#")[0]]

    global_batches = []
    per = batch_size
    for i in range(batches):
        chunk = pooled[i * per : (i + 1) * per]
        global_batches.append(Batch(batch_id=i, rows=tuple(chunk)))

    start = time.perf_counter()
    run_batches_sharded(
        global_batches, batch_mapping, workers=workers, shards_per_batch=workers
    )
    elapsed = time.perf_counter() - start

    passed = elapsed <= budget
    return CheckResult(
        "throughput",
        passed,
        f"{batches} batches on {workers} workers in {elapsed:.2f}s (budget {budget:.1f}s)",
    )


# ---------------------------------------------------------------------------
# 8. Cleaning trips split by orientation even when sites share a name.
# ---------------------------------------------------------------------------
def _cleaning_setup():
    ds = build_cleaning_dataset()
    model = OrientationModel(ds.mapping())
    model.train(ds.rows())
    jobs = jobs_from_specs(ds.specs)
    return ds, model, jobs


def check_clean_same_name_split() -> CheckResult:
    _ds, model, jobs = _cleaning_setup()
    losses = loss_curves_solo(jobs, model)
    schedule = schedule_fleet(jobs, model, losses, CLEAN_CREWS)

    trips = schedule.trips()
    mixed = [k for k, v in trips.items() if len({a.orientation for a in v}) > 1]
    sites = {j.site for j in jobs}
    unsplit = [
        s
        for s in sites
        if len({t for t in trips if t.startswith(f"{s}:")})
        != len({a.orientation for a in schedule.assignments if a.site == s})
    ]
    violations = greedy_optimality_violations(schedule, losses, CLEAN_CREWS)
    passed = not mixed and not unsplit and not violations
    return CheckResult(
        "clean_same_name_split",
        passed,
        f"trips={sorted(trips)}, mixed={mixed}, unsplit_sites={unsplit}, "
        f"optimality_violations={len(violations)}",
    )


# ---------------------------------------------------------------------------
# 9. Swapping the east/west inference shards cannot move a predicted loss,
#    and the dispatched windows must come out identical.
# ---------------------------------------------------------------------------
def check_clean_shard_swap() -> CheckResult:
    _ds, model, jobs = _cleaning_setup()
    solo = loss_curves_solo(jobs, model)

    groups = shard_jobs_by_orientation(jobs, model)
    east_shard = groups["east"]
    west_shard = groups["west"]
    swapped = loss_curves_sharded([west_shard, east_shard], model, workers=2)
    normal = loss_curves_sharded([east_shard, west_shard], model, workers=2)

    worst = 0.0
    for roof_id, curve in solo.items():
        for a, b in zip(curve, swapped[roof_id]):
            worst = max(worst, abs(a - b))

    def windows(losses):
        plan = schedule_fleet(jobs, model, losses, CLEAN_CREWS)
        return {
            a.roof_id: (a.start_slot, a.duration_slots, a.crew_id)
            for a in plan.assignments
        }

    same_windows = windows(solo) == windows(swapped) == windows(normal)
    passed = worst < CLEAN_KWH_TOLERANCE and same_windows
    return CheckResult(
        "clean_shard_swap",
        passed,
        f"max |d_loss|={worst:.2e} kWh (tol {CLEAN_KWH_TOLERANCE}), "
        f"identical_windows={same_windows}",
    )


# ---------------------------------------------------------------------------
# 10. Replay 30 logged cleanings (4 moved same-day): outage amounts must
#     match ground truth and no crew may be double-booked.
# ---------------------------------------------------------------------------
def check_clean_replay() -> CheckResult:
    ds, model, jobs = _cleaning_setup()
    records = simulate_replay(
        model,
        jobs,
        ds.specs,
        CLEAN_CREWS,
        days=CLEAN_REPLAY_DAYS,
        reschedules=CLEAN_REPLAY_RESCHEDULES,
        seed=SEED,
    )

    conflicts = crew_conflicts(records)
    planned_conflicts = planned_crew_conflicts(records)
    bad_logs = [
        r.record_id
        for r in records
        if abs(
            r.actual_outage_kwh
            - actual_outage_kwh(ds.specs[r.roof_id], r.actual_start, r.duration_slots)
        )
        > CLEAN_REPLAY_LOG_TOLERANCE
    ]
    rescheduled = [r for r in records if r.rescheduled]

    loss_curves = loss_curves_solo(jobs, model)
    model_err = 0.0
    for r in records:
        curve = loss_curves[r.roof_id]
        predicted = sum(curve[r.actual_start : r.actual_start + r.duration_slots])
        model_err = max(model_err, abs(predicted - r.actual_outage_kwh))

    passed = (
        len(records) == CLEAN_REPLAY_RECORDS
        and len(rescheduled) == CLEAN_REPLAY_RESCHEDULES
        and not conflicts
        and not planned_conflicts
        and not bad_logs
        and model_err < CLEAN_REPLAY_MODEL_TOLERANCE_KWH
    )
    return CheckResult(
        "clean_replay",
        passed,
        f"records={len(records)}, rescheduled={len(rescheduled)}, "
        f"crew_conflicts={len(conflicts)}, planned_conflicts={len(planned_conflicts)}, "
        f"bad_logs={len(bad_logs)}, max_model_err={model_err:.3f} kWh",
    )


# ---------------------------------------------------------------------------
# 11. Scoring throughput: 10k candidate windows evaluated within the budget
#     on two workers.
# ---------------------------------------------------------------------------
def check_clean_scoring_throughput() -> CheckResult:
    _ds, model, _jobs = _cleaning_setup()
    bench_jobs = []
    for i in range(CLEAN_BENCH_ROOFS):
        az = (60.0 + (i * 7) % 60) if i % 2 == 0 else (240.0 + (i * 7) % 60)
        roof_id = f"bench_{i}"
        model.set_azimuth(roof_id, az)
        bench_jobs.append(
            RoofJob(roof_id=roof_id, site=f"bench_site_{i % 37}", capacity=3.0 + (i % 7) * 0.5)
        )

    shards = split_round_robin(bench_jobs, CLEAN_BENCH_WORKERS * 2)
    start = time.perf_counter()
    curves = loss_curves_sharded(shards, model, workers=CLEAN_BENCH_WORKERS)
    scored = score_windows(curves)
    schedule_fleet(bench_jobs[: len(CLEAN_CREWS) * 6], model, curves, CLEAN_CREWS)
    elapsed = time.perf_counter() - start

    n_windows = sum(len(v) for v in scored.values())
    passed = n_windows >= CLEAN_BENCH_WINDOWS and elapsed <= CLEAN_BENCH_BUDGET_SECONDS
    return CheckResult(
        "clean_scoring_throughput",
        passed,
        f"{n_windows} windows on {CLEAN_BENCH_WORKERS} workers in "
        f"{elapsed:.3f}s (budget {CLEAN_BENCH_BUDGET_SECONDS:.2f}s)",
    )


# ---------------------------------------------------------------------------
# Aggregate.
# ---------------------------------------------------------------------------
def run_all(*, include_throughput: bool = True) -> list[CheckResult]:
    results = [
        check_order_invariance(),
        check_shard_equivalence(),
        check_separate_vs_mixed(),
        check_label_vs_install(),
        check_restore_no_stale_orientation(),
        check_output_signatures(),
        check_clean_same_name_split(),
        check_clean_shard_swap(),
        check_clean_replay(),
    ]
    if include_throughput:
        results.append(check_throughput())
        results.append(check_clean_scoring_throughput())
    return results


def main() -> int:
    results = run_all()
    width = max(len(r.name) for r in results)
    ok = True
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        ok = ok and r.passed
        print(f"[{status}] {r.name.ljust(width)}  {r.detail}")
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
