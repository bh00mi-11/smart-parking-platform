"""End-to-end service connecting LightGBM forecasts, ORS travel time, and backup recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import pandas as pd

from .arrival import ArrivalProbabilityResult, estimate_arrival_probability
from .config import (
    BACKUP_PROBABILITY_THRESHOLD,
    DEFAULT_MIN_FREE_SLOTS,
    DEFAULT_TRUTH_CSV,
    FALLBACK_URBAN_SPEED_KMH,
    HORIZONS_MINUTES,
    STEP_MINUTES,
    TRAIN_DAYS,
    TZ_OFFSET_HOURS,
)
from .data import load_truth_dataset, split_train_test_chronological
from .evaluate import compute_regression_metrics
from .features import build_feature_table, prepare_horizon_splits, target_column_name
from .model import LightGBMHorizonModel, load_lightgbm
from .recommend import RecommendationResponse, ZoneEvaluation, rank_backup_zones
from .travel_time import estimate_travel_time


@dataclass(frozen=True)
class ForecastBundle:
    """In-memory trained multi-horizon LightGBM models and calibrated RMSEs."""

    models: dict[int, LightGBMHorizonModel]
    feature_columns: list[str]
    zone_map: dict[str, int]
    type_map: dict[str, int]
    rmse_by_horizon: dict[int, float]
    rmse_by_zone_horizon: dict[tuple[str, int], float]

    def rmse_for_zone(self, zone_id: str, horizon_minutes: int) -> float:
        return self.rmse_by_zone_horizon.get(
            (zone_id, horizon_minutes),
            self.rmse_by_horizon[horizon_minutes],
        )


def train_forecast_bundle(
    data_path: str | Path = DEFAULT_TRUTH_CSV,
    train_days: int = TRAIN_DAYS,
) -> ForecastBundle:
    """Train 15/30/60m LightGBM models chronologically and calibrate test RMSEs."""
    load_lightgbm()
    raw_df = load_truth_dataset(data_path)
    _, _, split_ts = split_train_test_chronological(raw_df, train_days=train_days)
    feat_df, feature_columns = build_feature_table(raw_df, step_minutes=STEP_MINUTES)

    models: dict[int, LightGBMHorizonModel] = {}
    rmse_by_horizon: dict[int, float] = {}
    rmse_by_zone_horizon: dict[tuple[str, int], float] = {}
    zone_map: dict[str, int] = {}
    type_map: dict[str, int] = {}

    for horizon_min in HORIZONS_MINUTES:
        train_split, test_split = prepare_horizon_splits(
            feat_df,
            split_ts=split_ts,
            horizon_minutes=horizon_min,
        )
        if not zone_map:
            zone_map = {
                str(z): int(code)
                for z, code in zip(train_split["zone_id"], train_split["zone_id_code"])
            }
            type_map = {
                str(t): int(code)
                for t, code in zip(train_split["zone_type"], train_split["zone_type_code"])
            }

        model = LightGBMHorizonModel(
            horizon_minutes=horizon_min,
            feature_columns=feature_columns,
        ).fit(train_split)
        preds = model.predict(test_split)
        target_col = target_column_name(horizon_min)

        overall_metrics = compute_regression_metrics(test_split[target_col], preds)
        rmse_by_horizon[horizon_min] = overall_metrics["rmse"]

        for zone_id, zone_group in test_split.groupby("zone_id", sort=False):
            z_metrics = compute_regression_metrics(
                zone_group[target_col],
                preds.loc[zone_group.index],
            )
            rmse_by_zone_horizon[(str(zone_id), horizon_min)] = z_metrics["rmse"]

        models[horizon_min] = model

    return ForecastBundle(
        models=models,
        feature_columns=feature_columns,
        zone_map=zone_map,
        type_map=type_map,
        rmse_by_horizon=rmse_by_horizon,
        rmse_by_zone_horizon=rmse_by_zone_horizon,
    )


def occupancy_updates_to_dataframe(
    updates: Sequence[Mapping[str, Any]],
    *,
    tz_offset_hours: float = TZ_OFFSET_HOURS,
    event_flags_by_ts: Mapping[pd.Timestamp, int] | None = None,
) -> pd.DataFrame:
    """Convert backend OccupancyUpdate JSON payloads into forecasting input rows."""
    if not updates:
        raise ValueError("updates sequence cannot be empty.")

    rows = []
    for u in updates:
        ts = pd.to_datetime(u["timestamp"], utc=True)
        capacity = int(u["capacity"])
        free_mid = 0.5 * (float(u["free_low"]) + float(u["free_high"]))
        occupied_est = min(float(capacity), max(0.0, float(capacity) - free_mid))
        local_ts = ts + timedelta(hours=tz_offset_hours)
        event_flag = int(event_flags_by_ts.get(ts, 0)) if event_flags_by_ts else 0
        rows.append(
            {
                "timestamp": ts,
                "facility_id": u["facility_id"],
                "zone_id": u["zone_id"],
                "zone_type": u["zone_type"],
                "capacity": capacity,
                "occupied": occupied_est,
                "free": free_mid,
                "event_flag": event_flag,
                "weekday": local_ts.weekday(),
                "hour_local": round(local_ts.hour + local_ts.minute / 60.0, 2),
            }
        )

    df = pd.DataFrame(rows).sort_values(["zone_id", "timestamp"], kind="mergesort")
    return df.drop_duplicates(subset=["zone_id", "timestamp"], keep="last").reset_index(drop=True)


def forecast_zone_horizons(
    bundle: ForecastBundle,
    zone_history: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    step_minutes: int = STEP_MINUTES,
) -> tuple[float, dict[int, float]]:
    """Run 15/30/60m LightGBM models on the latest row of a zone's history."""
    if isinstance(zone_history, pd.DataFrame):
        history_df = zone_history.copy()
    else:
        history_df = occupancy_updates_to_dataframe(zone_history)

    if history_df.empty:
        raise ValueError("zone_history cannot be empty.")

    feat_df, _ = build_feature_table(history_df, step_minutes=step_minutes)
    feat_df["zone_id_code"] = feat_df["zone_id"].map(bundle.zone_map).fillna(-1).astype(int)
    feat_df["zone_type_code"] = feat_df["zone_type"].map(bundle.type_map).fillna(-1).astype(int)

    latest_row = feat_df.sort_values("timestamp", kind="mergesort").iloc[[-1]]
    current_occupied = float(latest_row["occupied"].iloc[0])

    forecasts = {
        horizon_min: float(model.predict(latest_row).iloc[0])
        for horizon_min, model in bundle.models.items()
    }
    return current_occupied, forecasts


def fetch_backend_zone_data(
    backend_url: str,
    *,
    history_limit: int = 288,
    timeout_seconds: float = 5.0,
    client: httpx.Client | Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Fetch GET /zones and recent GET /zones/{zone_id}/occupancy from backend API."""
    base = backend_url.rstrip("/")
    own_client = client is None
    http = httpx.Client(base_url=base, timeout=timeout_seconds) if own_client else client
    try:
        zones_resp = http.get(f"{base}/zones" if not own_client else "/zones")
        zones_resp.raise_for_status()
        zones = zones_resp.json()

        histories: dict[str, list[dict[str, Any]]] = {}
        for z in zones:
            zid = z["zone_id"]
            if z.get("latest") is None:
                continue
            path = f"/zones/{zid}/occupancy"
            url = f"{base}{path}" if not own_client else path
            hist_resp = http.get(url, params={"limit": history_limit})
            hist_resp.raise_for_status()
            histories[zid] = hist_resp.json()
        return zones, histories
    finally:
        if own_client:
            http.close()


def _parse_valid_price(raw_price: Any) -> float | None:
    """Return finite non-negative hourly price, or None when missing/invalid."""
    if raw_price is None or isinstance(raw_price, bool):
        return None
    try:
        val = float(raw_price)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _parse_valid_coord(raw_val: Any) -> float | None:
    """Return finite coordinate float, or None when missing/invalid."""
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def recommend_from_zone_snapshots(
    *,
    bundle: ForecastBundle,
    zones: Sequence[Mapping[str, Any]],
    driver_lat: float,
    driver_lon: float,
    histories_by_zone: Mapping[str, pd.DataFrame | Sequence[Mapping[str, Any]]] | None = None,
    primary_zone_id: str | None = None,
    preference: str | None = None,
    min_free_slots: int = DEFAULT_MIN_FREE_SLOTS,
    threshold: float = BACKUP_PROBABILITY_THRESHOLD,
    ors_api_key: str | None = None,
    fallback_speed_kmh: float = FALLBACK_URBAN_SPEED_KMH,
    ors_client: httpx.Client | Any | None = None,
    top_k: int | None = None,
) -> RecommendationResponse:
    """Compute travel time, forecasted arrival probability, and backup recommendations.

    Consumes zone dictionaries matching the backend ``GET /zones`` payload shape
    and optional per-zone occupancy history matching ``GET /zones/{id}/occupancy``
    (or simulator DataFrames).
    """
    evaluations: list[ZoneEvaluation] = []
    skipped: list[tuple[str, str]] = []
    histories = histories_by_zone or {}

    for z in zones:
        zone_id = str(z["zone_id"])
        latest = z.get("latest")
        if latest is None:
            skipped.append((zone_id, "missing_latest_occupancy"))
            continue

        capacity = int(z["capacity"])
        if capacity < min_free_slots:
            skipped.append((zone_id, f"capacity_below_min_free_slots ({capacity} < {min_free_slots})"))
            continue

        dest_lat = _parse_valid_coord(z.get("lat"))
        dest_lon = _parse_valid_coord(z.get("lon"))
        if dest_lat is None or dest_lon is None:
            skipped.append((zone_id, "missing_or_invalid_coordinates"))
            continue

        zone_history = histories.get(zone_id)
        if zone_history is None or (isinstance(zone_history, pd.DataFrame) and zone_history.empty) or (
            not isinstance(zone_history, pd.DataFrame) and len(zone_history) == 0
        ):
            zone_history = [latest]

        current_occ, forecasts = forecast_zone_horizons(bundle, zone_history)
        rmse_map = {
            h: bundle.rmse_for_zone(zone_id, h)
            for h in HORIZONS_MINUTES
        }

        travel = estimate_travel_time(
            driver_lat,
            driver_lon,
            dest_lat,
            dest_lon,
            api_key=ors_api_key,
            fallback_speed_kmh=fallback_speed_kmh,
            client=ors_client,
        )

        arrival: ArrivalProbabilityResult = estimate_arrival_probability(
            zone_id=zone_id,
            capacity=capacity,
            current_occupied=current_occ,
            forecasts_by_horizon=forecasts,
            rmse_by_horizon=rmse_map,
            eta_minutes=travel.eta_minutes,
            free_low=float(latest["free_low"]),
            free_high=float(latest["free_high"]),
            interval_level=float(latest.get("interval_level", 0.80)),
            min_free_slots=min_free_slots,
        )

        evaluations.append(
            ZoneEvaluation(
                facility_id=str(z["facility_id"]),
                facility_name=str(z.get("facility_name", z["facility_id"])),
                zone_id=zone_id,
                zone_type=str(z["zone_type"]),
                price_per_hour=_parse_valid_price(z.get("price_per_hour")),
                travel_time=travel,
                arrival=arrival,
            )
        )

    return rank_backup_zones(
        evaluations,
        primary_zone_id=primary_zone_id,
        threshold=threshold,
        preference=preference,
        skipped_zones=skipped,
        top_k=top_k,
    )


def build_demo_zone_snapshots_from_simulator(
    truth_csv: str | Path = DEFAULT_TRUTH_CSV,
    origin_timestamp: str = "2026-11-13T14:00:00Z",
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    """Build GET /zones-shaped snapshots from simulator truth.csv + zone coordinates."""
    from backend.simulator.zones import ZONES

    df = load_truth_dataset(truth_csv)
    target_ts = pd.to_datetime(origin_timestamp, utc=True)
    hist_df = df[df["timestamp"] <= target_ts].copy()
    if hist_df.empty:
        raise ValueError(f"No simulator rows found at or before {origin_timestamp}")

    zones_payload: list[dict[str, Any]] = []
    histories: dict[str, pd.DataFrame] = {}

    for spec in ZONES:
        z_hist = hist_df[hist_df["zone_id"] == spec.zone_id].sort_values("timestamp")
        if z_hist.empty:
            continue
        last = z_hist.iloc[-1]
        free_exact = int(last["free"])
        # Illustrate open-lot uncertainty (±4 slots) vs exact managed snapshot.
        half_w = 0 if spec.zone_type == "managed" else 4
        free_low = max(0, free_exact - half_w)
        free_high = min(spec.capacity, free_exact + half_w)

        latest_update = {
            "facility_id": spec.facility_id,
            "zone_id": spec.zone_id,
            "timestamp": last["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zone_type": spec.zone_type,
            "capacity": spec.capacity,
            "free_low": free_low,
            "free_high": free_high,
            "source": "simulator",
            "confidence": 0.90 if spec.zone_type == "managed" else 0.88,
            "age_seconds": 0.0,
            "interval_level": 0.80,
        }
        zones_payload.append(
            {
                "facility_id": spec.facility_id,
                "facility_name": spec.facility_name,
                "zone_id": spec.zone_id,
                "zone_type": spec.zone_type,
                "capacity": spec.capacity,
                "price_per_hour": spec.price_per_hour,
                "lat": spec.lat,
                "lon": spec.lon,
                "latest": latest_update,
            }
        )
        histories[spec.zone_id] = z_hist.tail(288).copy()

    return zones_payload, histories


def format_recommendation_report(resp: RecommendationResponse) -> str:
    """Format a readable summary of primary-zone probability and backup zones."""
    lines: list[str] = []
    if resp.primary_zone is not None:
        p = resp.primary_zone
        lines.append(
            f"Primary Zone: {p.zone_id} ({p.facility_name}) | "
            f"ETA={p.travel_time.eta_minutes:.1f}m ({p.travel_time.distance_km:.2f} km, {p.travel_time.source}) | "
            f"Pred Free={p.arrival.predicted_free:.1f}/{p.arrival.capacity} | "
            f"Arrival Prob={p.arrival.arrival_probability:.1%} | "
            f"Backup Triggered={resp.backup_triggered} (threshold={resp.threshold:.0%})"
        )
    else:
        lines.append(f"Primary Zone: none/ineligible | Backup Triggered={resp.backup_triggered}")

    if resp.warning:
        lines.append(f"WARNING: {resp.warning}")

    if resp.recommendations:
        lines.append(f"\nRanked Alternative / Backup Zones (preference={resp.preference}):")
        for rec in resp.recommendations:
            ev = rec.evaluation
            price_str = f"{ev.price_per_hour:.0f}/hr" if ev.price_per_hour is not None else "N/A"
            lines.append(
                f"  #{rec.rank} {ev.zone_id} ({ev.facility_name}): "
                f"P={ev.arrival.arrival_probability:.1%}, "
                f"PredFree={ev.arrival.predicted_free:.1f}/{ev.arrival.capacity}, "
                f"ETA={ev.travel_time.eta_minutes:.1f}m ({ev.travel_time.source}), "
                f"Price={price_str}, "
                f"Score={rec.composite_score:.4f} "
                f"[prob={rec.probability_score:.2f}, time={rec.travel_time_score:.2f}, price={rec.price_score:.2f}]"
            )
    return "\n".join(lines)


def main() -> None:
    """Demonstrate multi-zone arrival probability and backup recommendation."""
    bundle = train_forecast_bundle(DEFAULT_TRUTH_CSV)
    # Friday 19:30 IST (14:00 UTC) near Stadium Event Zone (busy event peak).
    zones, histories = build_demo_zone_snapshots_from_simulator(
        DEFAULT_TRUTH_CSV,
        origin_timestamp="2026-11-13T14:00:00Z",
    )
    response = recommend_from_zone_snapshots(
        bundle=bundle,
        zones=zones,
        driver_lat=18.6600,
        driver_lon=73.8800,
        histories_by_zone=histories,
        primary_zone_id="ZONE-EVENT-OPEN",
    )
    print(format_recommendation_report(response))


if __name__ == "__main__":
    main()

