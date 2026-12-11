"""Rooftop cleaning scheduler hanging off the orientation experiment window.

The same 48-slot daylight grid the orientation model predicts on is reused as
the scheduling horizon.  The model's predicted curve, scaled by capacity and
slot hours, is the energy a cleaning visit would take offline — the *loss* of
that window.  Dispatch ranks every roof's candidate windows by that loss,
lowest first, so each roof is booked into its own low-generation hours.

A cleaning *trip* is keyed by ``(site, orientation)``: two slopes that share a
site name but point different ways never ride the same trip.  Crews are a hard
resource — one crew, one roof at a time, never double-booked.

Inference for the loss curves can run in shards (workers in this process or
forked).  Every roof's curve depends only on its own azimuth and the merged
model weights, so shard boundaries and shard execution order cannot move a
prediction; the swap check in the harness rests on that.
"""

from __future__ import annotations

import multiprocessing as mp
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .config import CLEAN_DURATION_SLOTS, N_SAMPLES, SLOT_MINUTES
from .model import OrientationModel, bin_for_azimuth
from .scenarios import RoofSpec

SLOT_HOURS = SLOT_MINUTES / 60.0


@dataclass(frozen=True)
class RoofJob:
    roof_id: str
    site: str
    capacity: float


@dataclass(frozen=True)
class WindowScore:
    roof_id: str
    start_slot: int
    loss_kwh: float


@dataclass(frozen=True)
class Assignment:
    roof_id: str
    site: str
    orientation: str
    crew_id: str
    start_slot: int
    duration_slots: int
    loss_kwh: float

    @property
    def end_slot(self) -> int:
        return self.start_slot + self.duration_slots

    @property
    def trip_key(self) -> str:
        return f"{self.site}:{self.orientation}"


@dataclass(frozen=True)
class Schedule:
    assignments: tuple[Assignment, ...]

    def by_roof(self) -> dict[str, Assignment]:
        return {a.roof_id: a for a in self.assignments}

    def trips(self) -> dict[str, list[Assignment]]:
        out: dict[str, list[Assignment]] = {}
        for a in self.assignments:
            out.setdefault(a.trip_key, []).append(a)
        return out


def jobs_from_specs(specs: Mapping[str, RoofSpec]) -> list[RoofJob]:
    return [
        RoofJob(roof_id=s.roof_id, site=s.site, capacity=s.capacity)
        for s in specs.values()
    ]


# ---------------------------------------------------------------------------
# Loss curves: predicted kWh taken offline per slot.
# ---------------------------------------------------------------------------
def loss_curve_kwh(
    model: OrientationModel, roof_id: str, capacity: float
) -> tuple[float, ...]:
    return tuple(v * SLOT_HOURS for v in model.predict(roof_id, capacity))


def loss_curves_solo(
    jobs: Sequence[RoofJob], model: OrientationModel
) -> dict[str, tuple[float, ...]]:
    """One roof at a time — the reference every sharded run must match."""
    return {j.roof_id: loss_curve_kwh(model, j.roof_id, j.capacity) for j in jobs}


def shard_jobs_by_orientation(
    jobs: Sequence[RoofJob], model: OrientationModel
) -> dict[str, list[RoofJob]]:
    out: dict[str, list[RoofJob]] = {}
    for j in jobs:
        b = bin_for_azimuth(model.physical_azimuth(j.roof_id))
        out.setdefault(b, []).append(j)
    return out


def split_round_robin(jobs: Sequence[RoofJob], n_shards: int) -> list[list[RoofJob]]:
    shards: list[list[RoofJob]] = [[] for _ in range(max(1, n_shards))]
    for i, job in enumerate(jobs):
        shards[i % len(shards)].append(job)
    return [s for s in shards if s]


def _loss_shard_task(args) -> dict[str, tuple[float, ...]]:
    shard_jobs, model = args
    return {j.roof_id: loss_curve_kwh(model, j.roof_id, j.capacity) for j in shard_jobs}


def loss_curves_sharded(
    shards: Sequence[Sequence[RoofJob]],
    model: OrientationModel,
    *,
    workers: int = 1,
) -> dict[str, tuple[float, ...]]:
    """Evaluate loss curves shard by shard, in the given shard order."""
    tasks = [(list(js), model) for js in shards]
    merged: dict[str, tuple[float, ...]] = {}
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            merged.update(_loss_shard_task(task))
        return merged
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        for part in pool.imap(_loss_shard_task, tasks):
            merged.update(part)
    return merged


# ---------------------------------------------------------------------------
# Scoring: rank each roof's windows by own-generation loss, lowest first.
# ---------------------------------------------------------------------------
def _prefix_sums(values: Sequence[float]) -> list[float]:
    out = [0.0]
    for v in values:
        out.append(out[-1] + v)
    return out


def score_windows(
    loss_curves: Mapping[str, Sequence[float]],
    *,
    duration_slots: int = CLEAN_DURATION_SLOTS,
) -> dict[str, list[WindowScore]]:
    scored: dict[str, list[WindowScore]] = {}
    last_start = N_SAMPLES - duration_slots
    for roof_id, curve in loss_curves.items():
        pref = _prefix_sums(curve)
        wins = [
            WindowScore(roof_id, s, pref[s + duration_slots] - pref[s])
            for s in range(last_start + 1)
        ]
        wins.sort(key=lambda w: (w.loss_kwh, w.start_slot))
        scored[roof_id] = wins
    return scored


# ---------------------------------------------------------------------------
# Dispatch: global greedy over the ranked stream, crews as a hard resource.
# ---------------------------------------------------------------------------
def _crew_free(busy: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    return all(end <= s or start >= e for s, e in busy)


def schedule_fleet(
    jobs: Sequence[RoofJob],
    model: OrientationModel,
    loss_curves: Mapping[str, Sequence[float]],
    crews: Sequence[str],
    *,
    duration_slots: int = CLEAN_DURATION_SLOTS,
) -> Schedule:
    scored = score_windows(loss_curves, duration_slots=duration_slots)
    site_of = {j.roof_id: j.site for j in jobs}
    crews = tuple(sorted(crews))
    stream = sorted(
        (w for j in jobs for w in scored[j.roof_id]),
        key=lambda w: (w.loss_kwh, w.roof_id, w.start_slot),
    )
    busy: dict[str, list[tuple[int, int]]] = {c: [] for c in crews}
    assigned: dict[str, Assignment] = {}
    for w in stream:
        if w.roof_id in assigned:
            continue
        end = w.start_slot + duration_slots
        for crew in crews:
            if _crew_free(busy[crew], w.start_slot, end):
                busy[crew].append((w.start_slot, end))
                assigned[w.roof_id] = Assignment(
                    roof_id=w.roof_id,
                    site=site_of[w.roof_id],
                    orientation=bin_for_azimuth(model.physical_azimuth(w.roof_id)),
                    crew_id=crew,
                    start_slot=w.start_slot,
                    duration_slots=duration_slots,
                    loss_kwh=w.loss_kwh,
                )
                break
    missing = [j.roof_id for j in jobs if j.roof_id not in assigned]
    if missing:
        raise RuntimeError(f"no crew-feasible window for: {', '.join(sorted(missing))}")
    return Schedule(tuple(assigned[j.roof_id] for j in jobs))


def greedy_optimality_violations(
    schedule: Schedule,
    loss_curves: Mapping[str, Sequence[float]],
    crews: Sequence[str],
    *,
    duration_slots: int = CLEAN_DURATION_SLOTS,
    eps: float = 1e-12,
) -> list[str]:
    """Roofs whose assigned window beats a strictly lower-loss window that no
    crew occupies in the final plan — such a window was free when the roof was
    dispatched, so the greedy ranking would have taken it."""
    busy: dict[str, list[tuple[int, int]]] = {c: [] for c in crews}
    for a in schedule.assignments:
        busy[a.crew_id].append((a.start_slot, a.end_slot))
    scored = score_windows(loss_curves, duration_slots=duration_slots)
    violations: list[str] = []
    for a in schedule.assignments:
        for w in scored[a.roof_id]:
            if w.loss_kwh >= a.loss_kwh - eps:
                break
            end = w.start_slot + duration_slots
            if any(_crew_free(iv, w.start_slot, end) for iv in busy.values()):
                violations.append(
                    f"{a.roof_id}@{a.start_slot}({a.loss_kwh:.4f}kWh) loses to "
                    f"free window @{w.start_slot}({w.loss_kwh:.4f}kWh)"
                )
                break
    return violations


# ---------------------------------------------------------------------------
# Replay: historical cleaning log with same-day reschedules.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReplayRecord:
    record_id: str
    day: int
    roof_id: str
    crew_id: str
    planned_start: int
    actual_start: int
    duration_slots: int
    actual_outage_kwh: float

    @property
    def actual_end(self) -> int:
        return self.actual_start + self.duration_slots

    @property
    def rescheduled(self) -> bool:
        return self.actual_start != self.planned_start


def actual_outage_kwh(spec: RoofSpec, start_slot: int, duration_slots: int) -> float:
    """Ground-truth energy lost while the roof is offline, from the measured
    (physical) curve rather than the model."""
    measured = spec.measured()
    return sum(measured[start_slot : start_slot + duration_slots]) * SLOT_HOURS


def simulate_replay(
    model: OrientationModel,
    jobs: Sequence[RoofJob],
    specs: Mapping[str, RoofSpec],
    crews: Sequence[str],
    *,
    days: int,
    reschedules: int,
    seed: int,
    duration_slots: int = CLEAN_DURATION_SLOTS,
) -> list[ReplayRecord]:
    """Build a deterministic replay log: the fleet is scheduled once per day,
    then a few visits are moved same-day to crew-free slots."""
    loss_curves = loss_curves_solo(jobs, model)
    records: list[ReplayRecord] = []
    for day in range(days):
        plan = schedule_fleet(
            jobs, model, loss_curves, crews, duration_slots=duration_slots
        )
        for a in plan.assignments:
            records.append(
                ReplayRecord(
                    record_id=f"d{day}_{a.roof_id}",
                    day=day,
                    roof_id=a.roof_id,
                    crew_id=a.crew_id,
                    planned_start=a.start_slot,
                    actual_start=a.start_slot,
                    duration_slots=duration_slots,
                    actual_outage_kwh=actual_outage_kwh(
                        specs[a.roof_id], a.start_slot, duration_slots
                    ),
                )
            )

    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    moved = 0
    for idx in order:
        if moved >= reschedules:
            break
        rec = records[idx]
        same_crew = [
            r for r in records if r.day == rec.day and r.crew_id == rec.crew_id
        ]
        feasible = []
        for start in range(N_SAMPLES - rec.duration_slots + 1):
            if start == rec.planned_start:
                continue
            end = start + rec.duration_slots
            if all(
                r.record_id == rec.record_id
                or end <= r.actual_start
                or start >= r.actual_end
                for r in same_crew
            ):
                outage = actual_outage_kwh(specs[rec.roof_id], start, rec.duration_slots)
                if abs(outage - rec.actual_outage_kwh) > 1e-6:
                    feasible.append((start, outage))
        if not feasible:
            continue
        start, outage = rng.choice(feasible)
        records[idx] = ReplayRecord(
            record_id=rec.record_id,
            day=rec.day,
            roof_id=rec.roof_id,
            crew_id=rec.crew_id,
            planned_start=rec.planned_start,
            actual_start=start,
            duration_slots=rec.duration_slots,
            actual_outage_kwh=outage,
        )
        moved += 1
    return records


def crew_conflicts(records: Sequence[ReplayRecord]) -> list[tuple[str, str]]:
    """Pairs of records that put the same crew in two places at once."""
    by_crew_day: dict[tuple[str, int], list[ReplayRecord]] = {}
    for r in records:
        by_crew_day.setdefault((r.crew_id, r.day), []).append(r)
    conflicts: list[tuple[str, str]] = []
    for group in by_crew_day.values():
        ordered = sorted(group, key=lambda r: (r.actual_start, r.record_id))
        for prev, nxt in zip(ordered, ordered[1:]):
            if nxt.actual_start < prev.actual_end:
                conflicts.append((prev.record_id, nxt.record_id))
    return conflicts


def planned_crew_conflicts(records: Sequence[ReplayRecord]) -> list[tuple[str, str]]:
    """Same check against the *planned* starts — catches a dispatcher that
    double-books a crew before any same-day moves."""
    by_crew_day: dict[tuple[str, int], list[ReplayRecord]] = {}
    for r in records:
        by_crew_day.setdefault((r.crew_id, r.day), []).append(r)
    conflicts: list[tuple[str, str]] = []
    for group in by_crew_day.values():
        ordered = sorted(group, key=lambda r: (r.planned_start, r.record_id))
        for prev, nxt in zip(ordered, ordered[1:]):
            if nxt.planned_start < prev.planned_start + prev.duration_slots:
                conflicts.append((prev.record_id, nxt.record_id))
    return conflicts
