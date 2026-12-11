"""Fixed experiment constants.

The time grid is one daylight window of 48 quarter-hour samples.  All
tolerances come straight from the experiment contract so tests and the
runner cannot drift apart.
"""

from __future__ import annotations

N_SAMPLES = 48
SLOT_MINUTES = 15
SUNRISE_HOUR = 6.0
SUNSET_HOUR = 18.0

# Sun sweeps from due east to due west over the daylight window.
SUN_AZ_START = 90.0
SUN_AZ_END = 270.0
IRRADIANCE_PEAK = 1.0

EAST_AZ = 90.0
SOUTH_AZ = 180.0
WEST_AZ = 270.0

# Gaussian basis used by the per-roof regressor.
BASIS_K = 10
BASIS_SIGMA_SLOTS = 3.5
RIDGE = 1.0e-8

# Orientation bins (degrees, clockwise from north).
EAST_BIN = (45.0, 135.0)
WEST_BIN = (225.0, 315.0)

# Contract tolerances.
PEAK_INDEX_TOLERANCE = 1
NORMALIZED_PEAK_TOLERANCE = 0.0005

# Change classification.
OUTPUT_DISTANCE_CHANGE_SLOTS = 1.0
INPUT_MAPPING_CHANGE_DEG = 1.0

# Benchmark contract.
BENCH_BATCHES = 60
BENCH_WORKERS = 4
BENCH_BUDGET_SECONDS = 6.0
BENCH_BATCH_SIZE = 8

# Cleaning scheduler contract.
CLEAN_DURATION_SLOTS = 4          # one-hour cleaning visit
CLEAN_CREWS = ("crew_a", "crew_b")
CLEAN_KWH_TOLERANCE = 0.02        # shard-swap vs per-roof solo inference
CLEAN_REPLAY_DAYS = 5
CLEAN_REPLAY_RECORDS = 30
CLEAN_REPLAY_RESCHEDULES = 4
CLEAN_REPLAY_LOG_TOLERANCE = 1e-9
CLEAN_REPLAY_MODEL_TOLERANCE_KWH = 0.05
CLEAN_BENCH_ROOFS = 224
CLEAN_BENCH_WINDOWS = 10_000
CLEAN_BENCH_WORKERS = 2
CLEAN_BENCH_BUDGET_SECONDS = 0.7

SEED = 20261211
