"""Change classification and output-signature verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .config import (
    NORMALIZED_PEAK_TOLERANCE,
    N_SAMPLES,
    OUTPUT_DISTANCE_CHANGE_SLOTS,
    PEAK_INDEX_TOLERANCE,
)
from .model import OrientationModel
from .runner import predict_roofs, peak_index
from .scenarios import FieldDataset, RoofSpec, solo_training_rows


def curve_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """RMS difference in normalised-curve space, expressed in peak units."""
    pa = max(a) or 1.0
    pb = max(b) or 1.0
    return (
        sum((a[i] / pa - b[i] / pb) ** 2 for i in range(len(a))) / len(a)
    ) ** 0.5


@dataclass(frozen=True)
class ChangeVerdict:
    roof_id: str
    kind: str                  # "input_mapping" | "output_distribution"
    distribution_distance: float
    mapping_changed: bool
    physical_changed: bool


def _normalised_curve(spec: RoofSpec) -> tuple[float, ...]:
    raw = spec.measured()
    norm = max(raw) or 1.0
    return tuple(v / norm for v in raw)


def classify_changes(
    before: Mapping[str, RoofSpec],
    after: Mapping[str, RoofSpec],
    *,
    distance_threshold: float = OUTPUT_DISTANCE_CHANGE_SLOTS / N_SAMPLES,
) -> dict[str, ChangeVerdict]:
    """Tell a corrected label from a genuine output-distribution shift."""
    verdicts: dict[str, ChangeVerdict] = {}
    for roof_id, spec_b in before.items():
        spec_a = after[roof_id]
        dist = curve_distance(_normalised_curve(spec_b), _normalised_curve(spec_a))
        mapping_changed = spec_b.mapped_azimuth != spec_a.mapped_azimuth
        physical_changed = spec_b.physical_azimuth != spec_a.physical_azimuth
        kind = (
            "output_distribution"
            if dist >= distance_threshold
            else "input_mapping"
        )
        verdicts[roof_id] = ChangeVerdict(
            roof_id=roof_id,
            kind=kind,
            distribution_distance=dist,
            mapping_changed=mapping_changed,
            physical_changed=physical_changed,
        )
    return verdicts


@dataclass(frozen=True)
class OutputSignature:
    roof_id: str
    orientation: str
    peak_index: int
    normalized_peak: float


def solo_signatures(dataset: FieldDataset) -> dict[str, OutputSignature]:
    """Train each physical orientation on its own and read off its signature."""
    groups = solo_training_rows(dataset)
    physical_mapping = {
        r: s.physical_azimuth for r, s in dataset.specs.items()
    }
    signatures: dict[str, OutputSignature] = {}
    for orientation, rows in groups.items():
        model = OrientationModel(physical_mapping)
        model.train(rows)
        preds = predict_roofs(rows, model)
        for roof_id, pred in preds.items():
            signatures[roof_id] = OutputSignature(
                roof_id=roof_id,
                orientation=orientation,
                peak_index=pred.peak_index,
                normalized_peak=pred.normalized_peak,
            )
    return signatures


def verify_signatures(
    signatures: Mapping[str, OutputSignature],
    expected: Mapping[str, OutputSignature],
) -> dict[str, tuple[int, float]]:
    """Peak-index delta and normalized-peak error per roof against expectation."""
    problems: dict[str, tuple[int, float]] = {}
    for roof_id, exp in expected.items():
        got = signatures[roof_id]
        d_idx = abs(got.peak_index - exp.peak_index)
        d_peak = abs(got.normalized_peak - exp.normalized_peak)
        problems[roof_id] = (d_idx, d_peak)
    return problems


def signatures_within_tolerance(
    problems: Mapping[str, tuple[int, float]],
) -> bool:
    return all(
        d_idx <= PEAK_INDEX_TOLERANCE and d_peak < NORMALIZED_PEAK_TOLERANCE
        for d_idx, d_peak in problems.values()
    )


def measured_signature_for(
    azimuth: float, shading: Sequence[float]
) -> tuple[int, float]:
    """Ground-truth (peak index, normalised peak) from the physical response.

    The training target is ``measured / capacity``; since ``measured`` is scaled
    so its unshaded peak equals capacity, the normalised peak is
    ``max(unshaded * shading) / max(unshaded)``.
    """
    import math

    from .solar import clear_sky, sun_azimuths, unshaded_output

    target = math.radians(azimuth % 360.0)
    curve = [
        clear_sky()[t]
        * max(0.0, math.cos(math.radians(sun_azimuths()[t]) - target))
        * shading[t]
        for t in range(N_SAMPLES)
    ]
    denom = max(unshaded_output(azimuth)) or 1.0
    return peak_index(curve), (max(curve) or 1.0) / denom
