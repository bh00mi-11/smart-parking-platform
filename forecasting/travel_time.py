"""Driving travel-time estimation via OpenRouteService with Haversine fallback."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .config import (
    FALLBACK_URBAN_SPEED_KMH,
    ORS_API_KEY_ENV,
    ORS_DIRECTIONS_URL,
    ORS_TIMEOUT_SECONDS,
)

EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class TravelTimeResult:
    """Estimated route distance and driving duration from origin to destination."""

    origin_lat: float
    origin_lon: float
    dest_lat: float
    dest_lon: float
    distance_km: float
    eta_minutes: float
    source: Literal["ors", "haversine_fallback"]
    fallback_reason: str | None = None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers between two WGS84 coordinates."""
    p = math.pi / 180.0
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin(dlon / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def haversine_travel_time(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    fallback_speed_kmh: float = FALLBACK_URBAN_SPEED_KMH,
    reason: str | None = "fallback_requested",
) -> TravelTimeResult:
    """Estimate travel time from straight-line Haversine distance and urban speed."""
    if fallback_speed_kmh <= 0.0:
        raise ValueError("fallback_speed_kmh must be positive.")

    distance_km = haversine_km(origin_lat, origin_lon, dest_lat, dest_lon)
    eta_minutes = (distance_km / fallback_speed_kmh) * 60.0
    return TravelTimeResult(
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
        distance_km=round(distance_km, 3),
        eta_minutes=round(eta_minutes, 2),
        source="haversine_fallback",
        fallback_reason=reason,
    )


def estimate_travel_time(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    *,
    api_key: str | None = None,
    fallback_speed_kmh: float = FALLBACK_URBAN_SPEED_KMH,
    timeout_seconds: float = ORS_TIMEOUT_SECONDS,
    directions_url: str = ORS_DIRECTIONS_URL,
    client: httpx.Client | Any | None = None,
) -> TravelTimeResult:
    """Estimate driving time via OpenRouteService, falling back to Haversine.

    Never hardcodes API keys; reads ``ORS_API_KEY`` from the environment when
    ``api_key`` is not explicitly passed. Falls back cleanly on missing keys,
    network/HTTP errors, or malformed responses.
    """
    if fallback_speed_kmh <= 0.0:
        raise ValueError("fallback_speed_kmh must be positive.")

    if origin_lat == dest_lat and origin_lon == dest_lon:
        return TravelTimeResult(
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
            distance_km=0.0,
            eta_minutes=0.0,
            source="haversine_fallback",
            fallback_reason="zero_distance",
        )

    resolved_key = (api_key if api_key is not None else os.getenv(ORS_API_KEY_ENV, "")).strip()
    if not resolved_key:
        return haversine_travel_time(
            origin_lat,
            origin_lon,
            dest_lat,
            dest_lon,
            fallback_speed_kmh=fallback_speed_kmh,
            reason="missing_api_key",
        )

    payload = {
        "coordinates": [
            [float(origin_lon), float(origin_lat)],
            [float(dest_lon), float(dest_lat)],
        ]
    }
    headers = {
        "Authorization": resolved_key,
        "Content-Type": "application/json",
    }

    try:
        if client is not None:
            response = client.post(directions_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=timeout_seconds) as http_client:
                response = http_client.post(directions_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
        summary = data["routes"][0]["summary"]
        duration_sec = float(summary["duration"])
        distance_m = float(summary["distance"])
        if duration_sec < 0.0 or distance_m < 0.0:
            raise ValueError("Negative duration or distance returned by ORS.")
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return haversine_travel_time(
            origin_lat,
            origin_lon,
            dest_lat,
            dest_lon,
            fallback_speed_kmh=fallback_speed_kmh,
            reason=f"ors_unavailable: {type(exc).__name__}",
        )

    return TravelTimeResult(
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
        distance_km=round(distance_m / 1000.0, 3),
        eta_minutes=round(duration_sec / 60.0, 2),
        source="ors",
        fallback_reason=None,
    )

