"""Pure analytics, staleness status, and forecasting helpers for the Owner/Admin Console."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import pandas as pd

from .config import HORIZONS_MINUTES, ZONE_STALENESS_THRESHOLD_SECONDS
from .service import ForecastBundle, forecast_zone_horizons


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def compute_zone_status(
    latest: Mapping[str, Any] | None,
    *,
    now: datetime | None = None,
    staleness_threshold_seconds: float = ZONE_STALENESS_THRESHOLD_SECONDS,
) -> dict[str, Any]:
    """Classify a zone as Online, Stale, or No Data from latest.timestamp & latest.age_seconds.

    Client-side freshness rule:
    - If ``latest`` is ``None`` -> ``"No Data"``.
    - Otherwise compute ``effective_age_seconds = max(0, now - latest.timestamp) + latest.age_seconds``.
    - If ``effective_age_seconds <= staleness_threshold_seconds`` -> ``"Online"``,
      else ``"Stale"``.
    """
    if staleness_threshold_seconds < 0.0:
        raise ValueError("staleness_threshold_seconds must be non-negative.")

    if latest is None:
        return {
            "status": "No Data",
            "last_updated": None,
            "anchor_age_seconds": None,
            "elapsed_since_update_seconds": None,
            "effective_age_seconds": None,
        }

    now_utc = _utc_now(now)
    latest_ts = pd.to_datetime(latest["timestamp"], utc=True).to_pydatetime()
    elapsed = max(0.0, (now_utc - latest_ts).total_seconds())
    anchor_age = max(0.0, float(latest.get("age_seconds", 0.0)))
    effective_age = elapsed + anchor_age

    status = "Online" if effective_age <= staleness_threshold_seconds else "Stale"
    return {
        "status": status,
        "last_updated": latest_ts,
        "anchor_age_seconds": round(anchor_age, 1),
        "elapsed_since_update_seconds": round(elapsed, 1),
        "effective_age_seconds": round(effective_age, 1),
    }


def _estimate_free_occupied(capacity: int, latest: Mapping[str, Any]) -> tuple[float, float]:
    free_mid = 0.5 * (float(latest["free_low"]) + float(latest["free_high"]))
    free_clamped = min(float(capacity), max(0.0, free_mid))
    occupied_est = float(capacity) - free_clamped
    return free_clamped, occupied_est


def compute_overview_metrics(
    zones: Sequence[Mapping[str, Any]],
    *,
    now: datetime | None = None,
    staleness_threshold_seconds: float = ZONE_STALENESS_THRESHOLD_SECONDS,
) -> dict[str, Any]:
    """Aggregate overview KPIs from GET /zones without treating missing data as zero."""
    total_zones = len(zones)
    total_capacity = sum(int(z["capacity"]) for z in zones)

    reported_capacity = 0
    estimated_free = 0.0
    estimated_occupied = 0.0
    zones_with_data = 0
    zones_missing_data = 0
    online_zones = 0
    stale_zones = 0
    no_data_zones = 0

    for z in zones:
        cap = int(z["capacity"])
        latest = z.get("latest")
        st = compute_zone_status(
            latest,
            now=now,
            staleness_threshold_seconds=staleness_threshold_seconds,
        )["status"]

        if st == "Online":
            online_zones += 1
        elif st == "Stale":
            stale_zones += 1
        else:
            no_data_zones += 1

        if latest is None:
            zones_missing_data += 1
            continue

        zones_with_data += 1
        reported_capacity += cap
        free_est, occ_est = _estimate_free_occupied(cap, latest)
        estimated_free += free_est
        estimated_occupied += occ_est

    if reported_capacity > 0 and zones_with_data > 0:
        utilization_pct: float | None = round(100.0 * estimated_occupied / reported_capacity, 1)
        occ_out: float | None = round(estimated_occupied, 1)
        free_out: float | None = round(estimated_free, 1)
    else:
        utilization_pct = None
        occ_out = None
        free_out = None

    return {
        "total_zones": total_zones,
        "zones_with_data": zones_with_data,
        "zones_missing_data": zones_missing_data,
        "total_capacity": total_capacity,
        "reported_capacity": reported_capacity,
        "estimated_occupied_slots": occ_out,
        "estimated_free_slots": free_out,
        "overall_utilization_pct": utilization_pct,
        "online_zones": online_zones,
        "stale_zones": stale_zones,
        "no_data_zones": no_data_zones,
    }


def build_zone_management_table(
    zones: Sequence[Mapping[str, Any]],
    *,
    forecasts_by_zone: Mapping[str, Mapping[str, Any]] | None = None,
    now: datetime | None = None,
    staleness_threshold_seconds: float = ZONE_STALENESS_THRESHOLD_SECONDS,
) -> pd.DataFrame:
    """Build a readable zone status table distinguishing missing data from zero."""
    rows = []
    forecasts_map = forecasts_by_zone or {}

    for z in zones:
        zid = str(z["zone_id"])
        cap = int(z["capacity"])
        latest = z.get("latest")
        status_info = compute_zone_status(
            latest,
            now=now,
            staleness_threshold_seconds=staleness_threshold_seconds,
        )

        if latest is not None:
            free_est, occ_est = _estimate_free_occupied(cap, latest)
            free_range = f"{int(latest['free_low'])}–{int(latest['free_high'])}"
            util_pct: float | None = round(100.0 * occ_est / cap, 1) if cap > 0 else None
            last_updated_str = status_info["last_updated"].strftime("%Y-%m-%d %H:%M:%SZ")
        else:
            free_est = None
            free_range = "No Data"
            util_pct = None
            last_updated_str = "Never"

        f_info = forecasts_map.get(zid, {})
        pred_free_map = f_info.get("predicted_free_by_horizon", {})

        rows.append(
            {
                "facility_name": str(z.get("facility_name", z["facility_id"])),
                "zone_id": zid,
                "zone_type": str(z["zone_type"]),
                "capacity": cap,
                "price_per_hour": z.get("price_per_hour"),
                "current_free_est": round(free_est, 1) if free_est is not None else None,
                "free_range": free_range,
                "pred_free_15m": (
                    round(float(pred_free_map[15]), 1) if 15 in pred_free_map else None
                ),
                "utilization_pct": util_pct,
                "last_updated": last_updated_str,
                "age_seconds": status_info["anchor_age_seconds"],
                "status": status_info["status"],
            }
        )

    return pd.DataFrame(rows)


def compute_zone_utilization_summary(zones: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-zone utilization and identify highest/lowest among zones WITH data."""
    rows = []
    for z in zones:
        cap = int(z["capacity"])
        latest = z.get("latest")
        if latest is None:
            rows.append(
                {
                    "zone_id": str(z["zone_id"]),
                    "facility_name": str(z.get("facility_name", z["facility_id"])),
                    "capacity": cap,
                    "estimated_occupied": None,
                    "estimated_free": None,
                    "utilization_pct": None,
                    "has_data": False,
                }
            )
            continue

        free_est, occ_est = _estimate_free_occupied(cap, latest)
        util = round(100.0 * occ_est / cap, 1) if cap > 0 else 0.0
        rows.append(
            {
                "zone_id": str(z["zone_id"]),
                "facility_name": str(z.get("facility_name", z["facility_id"])),
                "capacity": cap,
                "estimated_occupied": round(occ_est, 1),
                "estimated_free": round(free_est, 1),
                "utilization_pct": util,
                "has_data": True,
            }
        )

    df = pd.DataFrame(rows)
    with_data = [r for r in rows if r["has_data"]]
    highest = max(with_data, key=lambda r: (r["utilization_pct"], r["estimated_occupied"])) if with_data else None
    lowest = min(with_data, key=lambda r: (r["utilization_pct"], r["estimated_occupied"])) if with_data else None

    return {
        "table": df,
        "highest_utilization_zone": highest,
        "lowest_utilization_zone": lowest,
        "zones_with_data": len(with_data),
        "zones_missing_data": len(rows) - len(with_data),
    }


def history_to_trend_dataframe(history_updates: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert GET /zones/{zone_id}/occupancy payloads into a trend DataFrame."""
    if not history_updates:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "capacity",
                "free_low",
                "free_high",
                "free_mid",
                "occupied_est",
                "utilization_pct",
                "source",
                "confidence",
            ]
        )

    rows = []
    for u in history_updates:
        cap = int(u["capacity"])
        free_mid, occ_est = _estimate_free_occupied(cap, u)
        rows.append(
            {
                "timestamp": pd.to_datetime(u["timestamp"], utc=True),
                "capacity": cap,
                "free_low": int(u["free_low"]),
                "free_high": int(u["free_high"]),
                "free_mid": round(free_mid, 2),
                "occupied_est": round(occ_est, 2),
                "utilization_pct": round(100.0 * occ_est / cap, 1) if cap > 0 else 0.0,
                "source": str(u["source"]),
                "confidence": float(u["confidence"]),
            }
        )

    return pd.DataFrame(rows).sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def compute_zone_forecasts_from_history(
    bundle: ForecastBundle,
    zone: Mapping[str, Any],
    history_updates: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Reuse LightGBM ForecastBundle on backend occupancy history for one zone."""
    latest = zone.get("latest")
    if latest is None and not history_updates:
        return None

    updates = list(history_updates) if history_updates else [latest]
    capacity = int(zone["capacity"])
    current_occ, forecasts_occ = forecast_zone_horizons(bundle, updates)
    forecasts_free = {
        h: round(max(0.0, min(float(capacity), float(capacity) - occ)), 1)
        for h, occ in forecasts_occ.items()
        if h in HORIZONS_MINUTES
    }
    return {
        "current_occupied": round(current_occ, 1),
        "predicted_occupied_by_horizon": {h: round(v, 1) for h, v in forecasts_occ.items()},
        "predicted_free_by_horizon": forecasts_free,
    }
