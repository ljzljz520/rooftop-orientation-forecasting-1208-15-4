"""Field scenarios: measured east/west curves, twin slopes and orientation edits.

Two sites carry identically *named* east and west slopes.  At one site a roof
is merely mislabelled on the map; at the other a roof was physically
re-installed.  Both look like "the azimuth in the record changed", but only the
second one changes the distribution of the measured output.  The builders here
keep that distinction explicit so the rest of the harness can exercise it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import EAST_AZ, SEED, WEST_AZ
from .model import TrainingRow
from .solar import (
    shading_east,
    shading_west,
    synthesize_output,
    unshaded_output,
)

CAPACITY_KW = 5.0


@dataclass(frozen=True)
class RoofSpec:
    roof_id: str
    site: str
    display_slope: str          # human/map label: "east" or "west"
    physical_azimuth: float     # where the panels actually point
    mapped_azimuth: float       # what the model's azimuth map currently says
    shading: tuple[float, ...]
    capacity: float

    def measured(self, *, noise_amp: float = 0.0, seed: int = 0) -> tuple[float, ...]:
        return synthesize_output(
            self.physical_azimuth,
            self.shading,
            scale=self.capacity / max(unshaded_output(self.physical_azimuth)),
            noise_amp=noise_amp,
            seed=seed,
        )

    def training_row(self, *, noise_amp: float = 0.0, seed: int = 0) -> TrainingRow:
        measured = self.measured(noise_amp=noise_amp, seed=seed)
        return TrainingRow(
            roof_id=self.roof_id,
            target=tuple(v / self.capacity for v in measured),
            capacity=self.capacity,
        )


@dataclass
class FieldDataset:
    specs: dict[str, RoofSpec] = field(default_factory=dict)

    def add(self, spec: RoofSpec) -> None:
        if spec.roof_id in self.specs:
            raise ValueError(f"duplicate roof {spec.roof_id}")
        self.specs[spec.roof_id] = spec

    def mapping(self) -> dict[str, float]:
        return {r: s.mapped_azimuth for r, s in self.specs.items()}

    def rows(self, *, noise_amp: float = 0.0) -> list[TrainingRow]:
        return [
            s.training_row(noise_amp=noise_amp, seed=SEED + i)
            for i, s in enumerate(self.specs.values())
        ]

    def update_mapping(self, roof_id: str, azimuth: float) -> None:
        old = self.specs[roof_id]
        self.specs[roof_id] = RoofSpec(
            roof_id=old.roof_id,
            site=old.site,
            display_slope=old.display_slope,
            physical_azimuth=old.physical_azimuth,
            mapped_azimuth=azimuth % 360.0,
            shading=old.shading,
            capacity=old.capacity,
        )


def build_field_dataset() -> FieldDataset:
    ds = FieldDataset()

    # Site A: clean reference pair, labels match reality.
    ds.add(
        RoofSpec(
            roof_id="ridge_east",
            site="north_ridge",
            display_slope="east",
            physical_azimuth=EAST_AZ,
            mapped_azimuth=EAST_AZ,
            shading=shading_east(),
            capacity=CAPACITY_KW,
        )
    )
    ds.add(
        RoofSpec(
            roof_id="ridge_west",
            site="north_ridge",
            display_slope="west",
            physical_azimuth=WEST_AZ,
            mapped_azimuth=WEST_AZ,
            shading=shading_west(),
            capacity=CAPACITY_KW,
        )
    )

    # Site B carries the same east/west slope names.
    #   canal_east: reality is east, the map label says west -> mapping fix only.
    #   canal_west: west roof was physically re-installed to east -> output moved.
    ds.add(
        RoofSpec(
            roof_id="canal_east",
            site="south_canal",
            display_slope="east",
            physical_azimuth=EAST_AZ,
            mapped_azimuth=WEST_AZ,   # stale/flipped label
            shading=shading_east(),
            capacity=CAPACITY_KW,
        )
    )
    ds.add(
        RoofSpec(
            roof_id="canal_west",
            site="south_canal",
            display_slope="west",
            physical_azimuth=EAST_AZ,  # re-installed west -> east
            mapped_azimuth=EAST_AZ,    # record already follows the install
            shading=shading_east(),
            capacity=CAPACITY_KW,
        )
    )
    return ds


def twin_before_after() -> dict[str, tuple[RoofSpec, RoofSpec]]:
    """Before/after snapshots for the two identically-named canal slopes."""
    before = {
        "canal_east": RoofSpec(
            roof_id="canal_east",
            site="south_canal",
            display_slope="east",
            physical_azimuth=EAST_AZ,   # was and is east
            mapped_azimuth=WEST_AZ,
            shading=shading_east(),
            capacity=CAPACITY_KW,
        ),
        "canal_west": RoofSpec(
            roof_id="canal_west",
            site="south_canal",
            display_slope="west",
            physical_azimuth=WEST_AZ,   # genuinely west before the install
            mapped_azimuth=WEST_AZ,
            shading=shading_west(),
            capacity=CAPACITY_KW,
        ),
    }
    after = {
        "canal_east": RoofSpec(
            roof_id="canal_east",
            site="south_canal",
            display_slope="east",
            physical_azimuth=EAST_AZ,   # unchanged reality
            mapped_azimuth=EAST_AZ,     # label corrected
            shading=shading_east(),
            capacity=CAPACITY_KW,
        ),
        "canal_west": RoofSpec(
            roof_id="canal_west",
            site="south_canal",
            display_slope="west",
            physical_azimuth=EAST_AZ,   # physically turned west -> east
            mapped_azimuth=EAST_AZ,
            shading=shading_east(),
            capacity=CAPACITY_KW,
        ),
    }
    return {k: (before[k], after[k]) for k in before}


def build_cleaning_dataset() -> FieldDataset:
    """Fleet for the cleaning scheduler: three sites, each with an east and a
    west slope sharing the site's name."""
    ds = FieldDataset()
    for site, capacity in (("harbor", 5.0), ("meridian", 6.0), ("delta", 4.5)):
        ds.add(
            RoofSpec(
                roof_id=f"{site}_east",
                site=site,
                display_slope="east",
                physical_azimuth=EAST_AZ,
                mapped_azimuth=EAST_AZ,
                shading=shading_east(),
                capacity=capacity,
            )
        )
        ds.add(
            RoofSpec(
                roof_id=f"{site}_west",
                site=site,
                display_slope="west",
                physical_azimuth=WEST_AZ,
                mapped_azimuth=WEST_AZ,
                shading=shading_west(),
                capacity=capacity,
            )
        )
    return ds


def build_east_west_pair(noise_amp: float = 0.0) -> tuple[TrainingRow, TrainingRow]:
    """The canonical east + west measured peak lines under one sun."""
    east = RoofSpec(
        roof_id="pair_east",
        site="pair",
        display_slope="east",
        physical_azimuth=EAST_AZ,
        mapped_azimuth=EAST_AZ,
        shading=shading_east(),
        capacity=CAPACITY_KW,
    )
    west = RoofSpec(
        roof_id="pair_west",
        site="pair",
        display_slope="west",
        physical_azimuth=WEST_AZ,
        mapped_azimuth=WEST_AZ,
        shading=shading_west(),
        capacity=CAPACITY_KW,
    )
    return (
        east.training_row(noise_amp=noise_amp, seed=SEED),
        west.training_row(noise_amp=noise_amp, seed=SEED + 1),
    )


def solo_training_rows(ds: FieldDataset) -> dict[str, list[TrainingRow]]:
    """Group rows by *physical* orientation for independent training."""
    groups: dict[str, list[TrainingRow]] = {"east": [], "west": []}
    for spec in ds.specs.values():
        key = "east" if spec.physical_azimuth % 360.0 < 180.0 else "west"
        groups[key].append(spec.training_row(seed=SEED))
    return {k: v for k, v in groups.items() if v}
