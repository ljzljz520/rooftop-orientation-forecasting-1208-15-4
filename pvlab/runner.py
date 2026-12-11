"""Shard-parallel batch runner.

A global batch is a set of training rows.  Rows may be split into shards that
workers turn into sufficient statistics independently; the parent sums the
statistics and solves once.  Because the solve depends only on the *sum*, the
result is independent of row order, shard order and shard boundaries, which is
exactly what the peak-time / peak-value invariance checks rest on.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Mapping, Sequence

from .config import BENCH_WORKERS
from .model import OrientationModel, StatsBundle, TrainingRow, accumulate


@dataclass(frozen=True)
class Batch:
    batch_id: int
    rows: tuple[TrainingRow, ...]


@dataclass(frozen=True)
class RoofPrediction:
    roof_id: str
    peak_index: int
    normalized_peak: float
    normalized_curve: tuple[float, ...]


def peak_index(curve: Sequence[float]) -> int:
    best = 0
    best_v = curve[0]
    for i in range(1, len(curve)):
        if curve[i] > best_v:
            best_v = curve[i]
            best = i
    return best


def _merged_stats(
    bundles: Sequence[StatsBundle],
) -> StatsBundle:
    merged = StatsBundle()
    for b in bundles:
        merged.add(b)
    return merged


def predict_roofs(
    rows: Sequence[TrainingRow],
    model: OrientationModel,
) -> dict[str, RoofPrediction]:
    out: dict[str, RoofPrediction] = {}
    for row in rows:
        curve = model.predict_normalized(row.roof_id)
        out[row.roof_id] = RoofPrediction(
            roof_id=row.roof_id,
            peak_index=peak_index(curve),
            normalized_peak=max(curve),
            normalized_curve=curve,
        )
    return out


def train_batch_single_process(
    batch: Batch, mapping: Mapping[str, float]
) -> dict[str, RoofPrediction]:
    model = OrientationModel(mapping)
    model.apply_stats(accumulate(batch.rows, mapping))
    return predict_roofs(batch.rows, model)


def _shard_task(args):
    shard_rows, mapping = args
    return accumulate(shard_rows, mapping)


def split_shards(rows: Sequence[TrainingRow], n_shards: int) -> list[list[TrainingRow]]:
    if n_shards <= 1:
        return [list(rows)]
    shards: list[list[TrainingRow]] = [[] for _ in range(n_shards)]
    # Round-robin keeps every shard non-empty whenever there are enough rows.
    for i, row in enumerate(rows):
        shards[i % n_shards].append(row)
    return shards


def _predict_batch_from_bundles(
    batch: Batch,
    bundles: Sequence[StatsBundle],
    mapping: Mapping[str, float],
) -> dict[str, RoofPrediction]:
    model = OrientationModel(mapping)
    model.apply_stats(_merged_stats(bundles))
    return predict_roofs(batch.rows, model)


def run_batches_sharded(
    batches: Sequence[Batch],
    mapping: Mapping[str, float],
    *,
    workers: int = BENCH_WORKERS,
    shards_per_batch: int | None = None,
) -> dict[int, dict[str, RoofPrediction]]:
    """Train every batch via shard workers and return per-roof predictions."""
    if shards_per_batch is None:
        shards_per_batch = workers

    tasks: list[tuple[list[TrainingRow], Mapping[str, float]]] = []
    layout: list[list[int]] = []
    for batch in batches:
        shards = split_shards(batch.rows, shards_per_batch)
        ids = []
        for shard in shards:
            tasks.append((shard, mapping))
            ids.append(len(tasks) - 1)
        layout.append(ids)

    bundles: list[StatsBundle | None] = [None] * len(tasks)
    if workers <= 1:
        for i, (shard_rows, m) in enumerate(tasks):
            bundles[i] = accumulate(shard_rows, m)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            for i, bundle in enumerate(
                pool.imap(_shard_task, tasks, chunksize=4)
            ):
                bundles[i] = bundle

    results: dict[int, dict[str, RoofPrediction]] = {}
    for batch, ids in zip(batches, layout):
        results[batch.batch_id] = _predict_batch_from_bundles(
            batch, [bundles[i] for i in ids], mapping  # type: ignore[list-item]
        )
    return results


def predictions_match(
    ref: Mapping[str, RoofPrediction],
    cand: Mapping[str, RoofPrediction],
) -> dict[str, tuple[int, float]]:
    """Per-roof (peak-index delta, normalized-peak error)."""
    out: dict[str, tuple[int, float]] = {}
    for roof_id, r in ref.items():
        c = cand[roof_id]
        out[roof_id] = (
            abs(r.peak_index - c.peak_index),
            abs(r.normalized_peak - c.normalized_peak),
        )
    return out
