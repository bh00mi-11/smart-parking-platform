"""Arrival-time occupancy interpolation and arrival probability estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Mapping

from .config import DEFAULT_MIN_FREE_SLOTS, HORIZONS_MINUTES, Z_80

_STANDARD_NORMAL = NormalDist(mu=0.0, sigma=1.0)


@dataclass(frozen=True)
class ArrivalProbabilityResult:
    """Estimated occupancy and probability of >= min_free_slots upon arrival."""

    zone_id: str
    eta_minutes: float
    horizon_capped: bool
    predicted_occupied: float
    predicted_free: float
    capacity: int
    min_free_slots: int
    sigma_obs: float
    sigma_forecast: float
    sigma_total: float
    arrival_probability: float
    notes: tuple[str, ...] = ()


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _z_for_interval_level(interval_level: float) -> float:
    """Return symmetric z-multiplier for interval coverage level in (0, 1)."""
    if not (0.0 < interval_level < 1.0):
        raise ValueError(f"interval_level must be in (0, 1), got {interval_level}")
    if math.isclose(interval_level, 0.80, abs_tol=1e-6):
        return Z_80
    return _STANDARD_NORMAL.inv_cdf(0.5 + interval_level / 2.0)


def observation_sigma_from_interval(
    free_low: float,
    free_high: float,
    interval_level: float = 0.80,
) -> float:
    """Extract current observation standard deviation from an OccupancyUpdate interval.

    Note: In ``vision/src/fusion.py`` and ``backend/simulator/engine.py``, the
    ``[free_low, free_high]`` interval already incorporates sensor noise AND
    ``age_seconds`` temporal drift. Using it directly avoids adding age drift a
    second time.
    """
    if free_high < free_low:
        raise ValueError(f"Invalid bounds: free_high ({free_high}) < free_low ({free_low})")
    if free_high == free_low:
        return 0.0
    z = _z_for_interval_level(interval_level)
    return (float(free_high) - float(free_low)) / (2.0 * z)


def interpolate_horizon_value(
    value_at_zero: float,
    values_by_horizon: Mapping[int, float],
    eta_minutes: float,
    max_horizon_minutes: int = max(HORIZONS_MINUTES),
) -> tuple[float, bool]:
    """Piecewise-linearly interpolate across (0, 15, 30, 60) minute anchors.

    Returns ``(interpolated_value, horizon_capped)``. When ``eta_minutes`` exceeds
    ``max_horizon_minutes`` (60m), caps at the ``max_horizon_minutes`` prediction
    and sets ``horizon_capped=True``.
    """
    if eta_minutes < 0.0:
        raise ValueError(f"eta_minutes cannot be negative, got {eta_minutes}")
    if max_horizon_minutes not in values_by_horizon:
        raise KeyError(f"Missing required max horizon {max_horizon_minutes}m in values_by_horizon.")

    anchors: list[tuple[float, float]] = [(0.0, float(value_at_zero))]
    for h in sorted(values_by_horizon):
        if h <= 0:
            raise ValueError(f"Forecast horizons must be positive, got {h}")
        anchors.append((float(h), float(values_by_horizon[h])))

    if eta_minutes == 0.0:
        return float(value_at_zero), False

    if eta_minutes > float(max_horizon_minutes):
        return float(values_by_horizon[max_horizon_minutes]), True

    for (h0, v0), (h1, v1) in zip(anchors[:-1], anchors[1:]):
        if eta_minutes <= h1:
            weight = (eta_minutes - h0) / (h1 - h0)
            return v0 + weight * (v1 - v0), False

    return float(values_by_horizon[max_horizon_minutes]), False


def estimate_arrival_probability(
    *,
    zone_id: str,
    capacity: int,
    current_occupied: float,
    forecasts_by_horizon: Mapping[int, float],
    rmse_by_horizon: Mapping[int, float],
    eta_minutes: float,
    free_low: float | None = None,
    free_high: float | None = None,
    interval_level: float = 0.80,
    min_free_slots: int = DEFAULT_MIN_FREE_SLOTS,
) -> ArrivalProbabilityResult:
    """Estimate P(free_at_arrival >= min_free_slots) for a single parking zone.

    Uncertainty assumptions (designed to avoid double-counting):
    1. ``sigma_obs`` comes from the current ``OccupancyUpdate`` interval width
       ``(free_high - free_low) / (2 * z)``, which already reflects source noise
       and elapsed ``age_seconds`` drift. When ``free_low``/``free_high`` are not
       supplied, ``sigma_obs`` defaults to ``0.0``.
    2. ``sigma_forecast`` interpolates horizon RMSE from ``0.0`` at ``eta=0`` up
       to the 60-minute RMSE (capped at 60m when ``eta > 60``).
    3. Assuming current observation error and future horizon evolution error are
       independent zero-mean errors, they combine in quadrature:
       ``sigma_total = sqrt(sigma_obs**2 + sigma_forecast**2)`` rather than
       being added linearly.
    """
    if capacity < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity}")
    if min_free_slots < 1:
        raise ValueError(f"min_free_slots must be >= 1, got {min_free_slots}")
    if eta_minutes < 0.0:
        raise ValueError(f"eta_minutes must be >= 0, got {eta_minutes}")

    notes: list[str] = []

    clamped_current = min(float(capacity), max(0.0, float(current_occupied)))
    raw_pred_occ, capped = interpolate_horizon_value(
        clamped_current,
        forecasts_by_horizon,
        eta_minutes=eta_minutes,
    )
    predicted_occupied = min(float(capacity), max(0.0, raw_pred_occ))
    predicted_free = float(capacity) - predicted_occupied

    if capped:
        notes.append(
            f"ETA ({eta_minutes:.1f} min) exceeds max 60m forecast horizon; "
            "prediction and forecast uncertainty are capped at 60m."
        )

    if free_low is not None and free_high is not None:
        sigma_obs = observation_sigma_from_interval(
            free_low=free_low,
            free_high=free_high,
            interval_level=interval_level,
        )
    else:
        sigma_obs = 0.0

    raw_sigma_forecast, _ = interpolate_horizon_value(
        0.0,
        rmse_by_horizon,
        eta_minutes=eta_minutes,
    )
    sigma_forecast = max(0.0, float(raw_sigma_forecast))
    sigma_total = math.hypot(sigma_obs, sigma_forecast)

    if min_free_slots > capacity:
        prob = 0.0
        notes.append("Requested min_free_slots exceeds zone capacity.")
    elif sigma_total <= 1e-9:
        prob = 1.0 if predicted_free >= float(min_free_slots) else 0.0
    else:
        # Continuity correction at (min_free_slots - 0.5) for discrete slot counts.
        threshold = float(min_free_slots) - 0.5
        z_score = (predicted_free - threshold) / sigma_total
        prob = min(1.0, max(0.0, _normal_cdf(z_score)))

    return ArrivalProbabilityResult(
        zone_id=zone_id,
        eta_minutes=round(float(eta_minutes), 2),
        horizon_capped=capped,
        predicted_occupied=round(predicted_occupied, 3),
        predicted_free=round(predicted_free, 3),
        capacity=int(capacity),
        min_free_slots=int(min_free_slots),
        sigma_obs=round(sigma_obs, 4),
        sigma_forecast=round(sigma_forecast, 4),
        sigma_total=round(sigma_total, 4),
        arrival_probability=round(prob, 4),
        notes=tuple(notes),
    )

