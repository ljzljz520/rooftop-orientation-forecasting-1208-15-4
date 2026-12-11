"""Deterministic solar geometry, shading curves and measured output synthesis."""

from __future__ import annotations

import math
import random

from .config import (
    IRRADIANCE_PEAK,
    N_SAMPLES,
    SUN_AZ_END,
    SUN_AZ_START,
)


def sun_azimuths() -> tuple[float, ...]:
    span = SUN_AZ_END - SUN_AZ_START
    return tuple(SUN_AZ_START + span * i / (N_SAMPLES - 1) for i in range(N_SAMPLES))


def clear_sky() -> tuple[float, ...]:
    return tuple(
        IRRADIANCE_PEAK * math.sin(math.pi * (i + 0.5) / N_SAMPLES)
        for i in range(N_SAMPLES)
    )


def panel_response(azimuth_deg: float) -> tuple[float, ...]:
    """Cosine response of a fixed panel to the sun's azimuth sweep."""
    target = math.radians(azimuth_deg % 360.0)
    return tuple(
        max(0.0, math.cos(math.radians(sun_az) - target)) for sun_az in sun_azimuths()
    )


def shading_east() -> tuple[float, ...]:
    """On-site morning obstruction on the east slope."""
    return tuple(
        1.0 - 0.45 * math.exp(-0.5 * ((i - 5.0) / 6.0) ** 2) for i in range(N_SAMPLES)
    )


def shading_west() -> tuple[float, ...]:
    """On-site afternoon obstruction on the west slope."""
    last = N_SAMPLES - 6.0
    return tuple(
        1.0 - 0.45 * math.exp(-0.5 * ((i - last) / 6.0) ** 2) for i in range(N_SAMPLES)
    )


def unshaded_output(azimuth_deg: float) -> tuple[float, ...]:
    sky = clear_sky()
    response = panel_response(azimuth_deg)
    return tuple(sky[i] * response[i] for i in range(N_SAMPLES))


def synthesize_output(
    physical_azimuth_deg: float,
    shading: tuple[float, ...],
    *,
    scale: float = 1.0,
    noise_amp: float = 0.0,
    seed: int = 0,
) -> tuple[float, ...]:
    base = unshaded_output(physical_azimuth_deg)
    out = [base[i] * shading[i] * scale for i in range(N_SAMPLES)]
    if noise_amp:
        rng = random.Random(seed)
        peak = max(out) if out else 0.0
        out = [v + noise_amp * peak * rng.uniform(-1.0, 1.0) for v in out]
        out = [max(0.0, v) for v in out]
    return tuple(out)
