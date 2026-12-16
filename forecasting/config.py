"""Configuration constants for the occupancy forecasting baseline."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DEFAULT_TRUTH_CSV = PROJECT_ROOT / "backend" / "sim_out" / "truth.csv"

STEP_MINUTES = 5
TZ_OFFSET_HOURS = 5.5  # Matches backend/simulator/engine.py local IST offset
TRAIN_DAYS = 7

HORIZONS_MINUTES: tuple[int, ...] = (15, 30, 60)

# Short-term lags (in minutes) require warmup before training/evaluation,
# while 1440m (24h) is kept as an optional lag that LightGBM handles natively with NaN on Day 0.
REQUIRED_LAG_MINUTES: tuple[int, ...] = (5, 10, 15, 30, 60, 120)
OPTIONAL_LAG_MINUTES: tuple[int, ...] = (1440,)
ALL_LAG_MINUTES: tuple[int, ...] = REQUIRED_LAG_MINUTES + OPTIONAL_LAG_MINUTES

ROLLING_WINDOWS_MINUTES: tuple[int, ...] = (30, 60)
DIFF_MINUTES: tuple[int, ...] = (15, 60)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "facility_id",
    "zone_id",
    "zone_type",
    "capacity",
    "occupied",
    "free",
    "event_flag",
    "weekday",
    "hour_local",
)

# Travel time & arrival probability defaults
ORS_API_KEY_ENV = "ORS_API_KEY"
ORS_DIRECTIONS_URL = "https://api.openrouteservice.org/v2/directions/driving-car"
ORS_TIMEOUT_SECONDS = 5.0
FALLBACK_URBAN_SPEED_KMH = 30.0

BACKUP_PROBABILITY_THRESHOLD = 0.70
DEFAULT_MIN_FREE_SLOTS = 1
Z_80 = 1.38  # Matches vision/src/fusion.py and backend/simulator/engine.py

# Transparent backup-zone ranking weights (must sum to 1.0)
RANKING_WEIGHTS: dict[str, float] = {
    "probability": 0.60,
    "travel_time": 0.25,
    "price": 0.15,
}

DEFAULT_PREFERENCE = "balanced"
VALID_PREFERENCES: tuple[str, ...] = (
    "balanced",
    "closest",
    "cheapest",
    "highest_availability",
)

# Owner/Admin Console defaults
BACKEND_URL_ENV = "PARKING_BACKEND_URL"
DEFAULT_BACKEND_URL = "http://localhost:8000"
ZONE_STALENESS_THRESHOLD_SECONDS = 900.0  # 15 minutes client-side freshness threshold

