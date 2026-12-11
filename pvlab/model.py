"""Orientation-conditioned profile model with mergeable sufficient statistics.

The model maps every roof key to a *physical* azimuth through an explicit
input mapping.  Only that mapped azimuth reaches the feature builder; display
labels and site names never do.  That separation is what lets the harness tell
an input-mapping correction apart from a real change of the output
distribution.

Each sample belongs to one orientation bin derived from the mapped azimuth.
Within a bin the model is a small ridge regression over a smooth time basis
multiplied by the geometric panel response.  Training is expressed purely as
sufficient statistics ``(X^T X, X^T y)``, so shards can be summed in any order
and merge to the exact single-process solution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from .config import (
    BASIS_K,
    BASIS_SIGMA_SLOTS,
    EAST_BIN,
    N_SAMPLES,
    RIDGE,
    WEST_BIN,
)
from .solar import clear_sky, sun_azimuths

BINS = ("east", "west", "other")


def bin_for_azimuth(azimuth_deg: float) -> str:
    az = azimuth_deg % 360.0
    if EAST_BIN[0] <= az < EAST_BIN[1]:
        return "east"
    if WEST_BIN[0] <= az < WEST_BIN[1]:
        return "west"
    return "other"


def _time_basis() -> tuple[tuple[float, ...], ...]:
    """Partition-of-unity Gaussian basis over the sample grid."""
    centers = [i * (N_SAMPLES - 1) / (BASIS_K - 1) for i in range(BASIS_K)]
    rows = []
    for t in range(N_SAMPLES):
        raw = [math.exp(-0.5 * ((t - c) / BASIS_SIGMA_SLOTS) ** 2) for c in centers]
        total = sum(raw)
        rows.append(tuple(v / total for v in raw))
    return tuple(rows)


BASIS = _time_basis()


def geometric_response(azimuth_deg: float) -> tuple[float, ...]:
    """Clear-sky irradiance times the panel response at each sample."""
    sky = clear_sky()
    target = math.radians(azimuth_deg % 360.0)
    out = []
    for t, sun_az in enumerate(sun_azimuths()):
        out.append(sky[t] * max(0.0, math.cos(math.radians(sun_az) - target)))
    return tuple(out)


@dataclass(frozen=True)
class TrainingRow:
    """One roof's normalised output curve plus everything needed to featurise."""

    roof_id: str
    target: tuple[float, ...]
    capacity: float


@dataclass
class BinStats:
    xtx: list[list[float]]
    xty: list[float]
    count: int = 0

    @classmethod
    def zeros(cls) -> "BinStats":
        k = BASIS_K
        return cls(xtx=[[0.0] * k for _ in range(k)], xty=[0.0] * k, count=0)

    def add(self, other: "BinStats") -> None:
        for i in range(BASIS_K):
            row = self.xtx[i]
            orow = other.xtx[i]
            for j in range(BASIS_K):
                row[j] += orow[j]
            self.xty[i] += other.xty[i]
        self.count += other.count


@dataclass
class StatsBundle:
    bins: dict[str, BinStats] = field(
        default_factory=lambda: {b: BinStats.zeros() for b in BINS}
    )

    def add(self, other: "StatsBundle") -> None:
        for b in BINS:
            self.bins[b].add(other.bins[b])


def accumulate(
    rows: Iterable[TrainingRow], mapping: Mapping[str, float]
) -> StatsBundle:
    bundle = StatsBundle()
    cache: dict[float, tuple[tuple[float, ...], ...]] = {}
    for row in rows:
        az = float(mapping[row.roof_id]) % 360.0
        b = bin_for_azimuth(az)
        feat = cache.get(az)
        if feat is None:
            resp = geometric_response(az)
            feat = tuple(
                tuple(BASIS[t][j] * resp[t] for j in range(BASIS_K))
                for t in range(N_SAMPLES)
            )
            cache[az] = feat
        stats = bundle.bins[b]
        xtx, xty = stats.xtx, stats.xty
        for t in range(N_SAMPLES):
            x = feat[t]
            y = row.target[t]
            for i in range(BASIS_K):
                xi = x[i]
                if xi == 0.0:
                    continue
                xty[i] += xi * y
                row_i = xtx[i]
                for j in range(i, BASIS_K):
                    row_i[j] += xi * x[j]
        stats.count += 1
    for stats in bundle.bins.values():
        for i in range(BASIS_K):
            for j in range(i):
                stats.xtx[i][j] = stats.xtx[j][i]
    return bundle


def _cholesky_solve(a: list[list[float]], b: list[float], ridge: float) -> list[float]:
    n = len(b)
    mat = [row[:] for row in a]
    for i in range(n):
        mat[i][i] += ridge
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        li = low[i]
        for j in range(i + 1):
            lj = low[j]
            acc = mat[i][j]
            for k in range(j):
                acc -= li[k] * lj[k]
            if i == j:
                li[j] = math.sqrt(acc if acc > 1e-15 else 1e-15)
            else:
                li[j] = acc / lj[j]
    z = [0.0] * n
    for i in range(n):
        acc = b[i]
        for k in range(i):
            acc -= low[i][k] * z[k]
        z[i] = acc / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = z[i]
        for k in range(i + 1, n):
            acc -= low[k][i] * x[k]
        x[i] = acc / low[i][i]
    return x


@dataclass
class ModelSnapshot:
    """Portable model state used for shard merge and checkpoint restore."""

    weights: dict[str, list[float]]
    mapping: dict[str, float]
    version: int


class OrientationModel:
    def __init__(self, mapping: Mapping[str, float] | None = None) -> None:
        self.mapping: dict[str, float] = {
            k: float(v) % 360.0 for k, v in (mapping or {}).items()
        }
        self.weights: dict[str, list[float]] = {
            b: [0.0] * BASIS_K for b in BINS
        }
        self.version = 0

    # -- input mapping ---------------------------------------------------
    def set_azimuth(self, roof_id: str, azimuth_deg: float, *, note: str = "") -> None:
        az = float(azimuth_deg) % 360.0
        self.mapping[roof_id] = az
        self.version += 1

    def physical_azimuth(self, roof_id: str) -> float:
        return self.mapping[roof_id]

    # -- training --------------------------------------------------------
    def train(self, rows: Sequence[TrainingRow]) -> None:
        merged = accumulate(rows, self.mapping)
        self.apply_stats(merged)

    def apply_stats(self, bundle: StatsBundle) -> None:
        for b in BINS:
            stats = bundle.bins[b]
            if stats.count:
                self.weights[b] = _cholesky_solve(stats.xtx, stats.xty, RIDGE)
            else:
                self.weights[b] = [0.0] * BASIS_K
        self.version += 1

    # -- inference -------------------------------------------------------
    def predict_normalized(self, roof_id: str) -> tuple[float, ...]:
        az = self.physical_azimuth(roof_id)
        b = bin_for_azimuth(az)
        w = self.weights[b]
        resp = geometric_response(az)
        return tuple(
            sum(w[j] * BASIS[t][j] for j in range(BASIS_K)) * resp[t]
            for t in range(N_SAMPLES)
        )

    def predict(self, roof_id: str, capacity: float) -> tuple[float, ...]:
        return tuple(capacity * v for v in self.predict_normalized(roof_id))

    # -- checkpoints -----------------------------------------------------
    def snapshot(self) -> ModelSnapshot:
        return ModelSnapshot(
            weights={b: w[:] for b, w in self.weights.items()},
            mapping=dict(self.mapping),
            version=self.version,
        )

    def restore(self, snap: ModelSnapshot) -> dict[str, float]:
        """Restore weights; never import a stale orientation into the model.

        The snapshot's azimuth table is only a verification record.  A roof's
        mapping survives restore iff the live model already holds the *same*
        azimuth.  Anything that disagrees, or that the live model does not know
        at all, is rejected and returned for the caller to report.
        """
        for b, w in snap.weights.items():
            self.weights[b] = w[:]
        rejected: dict[str, float] = {}
        for roof_id, az in snap.mapping.items():
            live = self.mapping.get(roof_id)
            if live is None or abs(live - az) > 1e-9:
                rejected[roof_id] = az
        self.version = max(self.version, snap.version) + 1
        return rejected


def train_by_orientation(
    rows: Sequence[TrainingRow], mapping: Mapping[str, float]
) -> dict[str, "OrientationModel"]:
    """Train one independent model per orientation bin."""
    out: dict[str, OrientationModel] = {}
    for b in BINS:
        subset = [r for r in rows if bin_for_azimuth(mapping[r.roof_id]) == b]
        if not subset:
            continue
        model = OrientationModel(mapping)
        model.train(subset)
        out[b] = model
    return out
