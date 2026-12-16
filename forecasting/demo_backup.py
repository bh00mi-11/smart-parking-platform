"""Realistic demonstration of backup zone recommendations and low-availability warnings.

Run from the repository root:
    .\\forecasting\\.venv\\Scripts\\python.exe -m forecasting.demo_backup
"""

from __future__ import annotations

from typing import Any

from .arrival import estimate_arrival_probability
from .config import (
    BACKUP_PROBABILITY_THRESHOLD,
    DEFAULT_MIN_FREE_SLOTS,
    DEFAULT_TRUTH_CSV,
    HORIZONS_MINUTES,
)
from .recommend import RecommendationResponse, ZoneEvaluation, rank_backup_zones
from .service import (
    ForecastBundle,
    build_demo_zone_snapshots_from_simulator,
    forecast_zone_horizons,
    train_forecast_bundle,
)
from .travel_time import estimate_travel_time


def _evaluate_zone_from_simulator(
    *,
    bundle: ForecastBundle,
    zone_payload: dict[str, Any],
    zone_history: Any,
    driver_lat: float,
    driver_lon: float,
) -> ZoneEvaluation:
    """Evaluate a zone using real simulator history, LightGBM forecasts, and travel time."""
    zone_id = str(zone_payload["zone_id"])
    latest = zone_payload["latest"]
    current_occ, forecasts = forecast_zone_horizons(bundle, zone_history)
    rmse_map = {h: bundle.rmse_for_zone(zone_id, h) for h in HORIZONS_MINUTES}

    travel = estimate_travel_time(
        driver_lat,
        driver_lon,
        float(zone_payload["lat"]),
        float(zone_payload["lon"]),
    )
    arrival = estimate_arrival_probability(
        zone_id=zone_id,
        capacity=int(zone_payload["capacity"]),
        current_occupied=current_occ,
        forecasts_by_horizon=forecasts,
        rmse_by_horizon=rmse_map,
        eta_minutes=travel.eta_minutes,
        free_low=float(latest["free_low"]),
        free_high=float(latest["free_high"]),
        interval_level=float(latest.get("interval_level", 0.80)),
        min_free_slots=DEFAULT_MIN_FREE_SLOTS,
    )
    return ZoneEvaluation(
        facility_id=str(zone_payload["facility_id"]),
        facility_name=str(zone_payload["facility_name"]),
        zone_id=zone_id,
        zone_type=str(zone_payload["zone_type"]),
        price_per_hour=float(zone_payload["price_per_hour"]),
        travel_time=travel,
        arrival=arrival,
    )


def _evaluate_zone_controlled(
    *,
    bundle: ForecastBundle,
    zone_payload: dict[str, Any],
    driver_lat: float,
    driver_lon: float,
    current_occupied: float,
    forecasts_by_horizon: dict[int, float],
    free_low: float,
    free_high: float,
) -> ZoneEvaluation:
    """Evaluate a zone using controlled congested occupancy inputs + real travel time & RMSE."""
    zone_id = str(zone_payload["zone_id"])
    rmse_map = {h: bundle.rmse_for_zone(zone_id, h) for h in HORIZONS_MINUTES}

    travel = estimate_travel_time(
        driver_lat,
        driver_lon,
        float(zone_payload["lat"]),
        float(zone_payload["lon"]),
    )
    arrival = estimate_arrival_probability(
        zone_id=zone_id,
        capacity=int(zone_payload["capacity"]),
        current_occupied=current_occupied,
        forecasts_by_horizon=forecasts_by_horizon,
        rmse_by_horizon=rmse_map,
        eta_minutes=travel.eta_minutes,
        free_low=free_low,
        free_high=free_high,
        interval_level=0.80,
        min_free_slots=DEFAULT_MIN_FREE_SLOTS,
    )
    return ZoneEvaluation(
        facility_id=str(zone_payload["facility_id"]),
        facility_name=str(zone_payload["facility_name"]),
        zone_id=zone_id,
        zone_type=str(zone_payload["zone_type"]),
        price_per_hour=float(zone_payload["price_per_hour"]),
        travel_time=travel,
        arrival=arrival,
    )


def run_scenario_1_congested_primary(bundle: ForecastBundle) -> RecommendationResponse:
    """Scenario 1: Congested primary zone (<70%) with real simulator backup alternatives.

    Note: The 14-day simulator truth.csv peaks at ~91.5% occupancy (min 9 free slots),
    so LightGBM predictions on unmodified simulator snapshots always yield ~100%
    arrival probability for min_free_slots=1. Therefore, Scenario 1 applies controlled
    near-full event-surge inputs ONLY to the primary zone (ZONE-EVENT-OPEN), while all
    5 alternative zones use real simulator history and real LightGBM forecasts.
    """
    driver_lat, driver_lon = 18.6600, 73.8800
    zones, histories = build_demo_zone_snapshots_from_simulator(
        DEFAULT_TRUTH_CSV,
        origin_timestamp="2026-11-13T14:00:00Z",
    )

    evaluations: list[ZoneEvaluation] = []
    for z in zones:
        zid = str(z["zone_id"])
        if zid == "ZONE-EVENT-OPEN":
            # Controlled event-surge congestion on primary zone (capacity=200):
            # 199 occupied currently (free_low=0, free_high=2) and forecast filling to 200.
            evaluations.append(
                _evaluate_zone_controlled(
                    bundle=bundle,
                    zone_payload=z,
                    driver_lat=driver_lat,
                    driver_lon=driver_lon,
                    current_occupied=199.0,
                    forecasts_by_horizon={15: 200.0, 30: 200.0, 60: 199.0},
                    free_low=0.0,
                    free_high=2.0,
                )
            )
        else:
            evaluations.append(
                _evaluate_zone_from_simulator(
                    bundle=bundle,
                    zone_payload=z,
                    zone_history=histories[zid],
                    driver_lat=driver_lat,
                    driver_lon=driver_lon,
                )
            )

    return rank_backup_zones(
        evaluations,
        primary_zone_id="ZONE-EVENT-OPEN",
        threshold=BACKUP_PROBABILITY_THRESHOLD,
    )


def run_scenario_2_all_low_availability(bundle: ForecastBundle) -> RecommendationResponse:
    """Scenario 2: Controlled citywide congestion where all zones fall below 70%.

    Reuses simulator zone coordinates/capacities/prices, real travel-time estimation,
    calibrated per-zone LightGBM RMSEs, real arrival probability math, and real
    ranking/warning logic with controlled near-full occupancy inputs across all 6 zones.
    """
    driver_lat, driver_lon = 18.5250, 73.8400  # ~0.86 km from Central Plaza
    zones, _ = build_demo_zone_snapshots_from_simulator(
        DEFAULT_TRUTH_CSV,
        origin_timestamp="2026-11-13T14:00:00Z",
    )

    # Controlled peak-saturation occupancy inputs (0 to 1.5 free spots expected at arrival)
    # paired with aged/noisy interval uncertainty so every zone drops below 70%.
    controlled_congestion: dict[str, tuple[float, dict[int, float], float, float]] = {
        "ZONE-LEVEL-1": (49.5, {15: 50.0, 30: 50.0, 60: 50.0}, 0.0, 2.0),
        "ZONE-LEVEL-2": (39.5, {15: 40.0, 30: 40.0, 60: 40.0}, 0.0, 2.0),
        "ZONE-MALL-ROOF": (118.0, {15: 119.5, 30: 120.0, 60: 120.0}, 0.0, 4.0),
        "ZONE-OPEN-SURFACE": (79.0, {15: 79.8, 30: 80.0, 60: 80.0}, 0.0, 6.0),
        "ZONE-EVENT-OPEN": (197.0, {15: 199.0, 30: 200.0, 60: 200.0}, 0.0, 8.0),
        "ZONE-STREET": (59.0, {15: 59.5, 30: 60.0, 60: 60.0}, 0.0, 5.0),
    }

    evaluations = [
        _evaluate_zone_controlled(
            bundle=bundle,
            zone_payload=z,
            driver_lat=driver_lat,
            driver_lon=driver_lon,
            current_occupied=controlled_congestion[z["zone_id"]][0],
            forecasts_by_horizon=controlled_congestion[z["zone_id"]][1],
            free_low=controlled_congestion[z["zone_id"]][2],
            free_high=controlled_congestion[z["zone_id"]][3],
        )
        for z in zones
    ]

    return rank_backup_zones(
        evaluations,
        primary_zone_id="ZONE-LEVEL-1",
        threshold=BACKUP_PROBABILITY_THRESHOLD,
    )


def _print_scenario(title: str, source_note: str, resp: RecommendationResponse) -> None:
    print(f"\n{'=' * 78}")
    print(title)
    print(f"Input note: {source_note}")
    print(f"{'=' * 78}")

    if resp.primary_zone is not None:
        p = resp.primary_zone
        print(
            f"Primary Zone       : {p.zone_id} ({p.facility_name})\n"
            f"Predicted Free     : {p.arrival.predicted_free:.2f} / {p.arrival.capacity} slots\n"
            f"Arrival Probability: {p.arrival.arrival_probability:.2%} "
            f"(sigma_total={p.arrival.sigma_total:.3f})\n"
            f"ETA / Travel Source: {p.travel_time.eta_minutes:.2f} min "
            f"({p.travel_time.distance_km:.2f} km, {p.travel_time.source})\n"
            f"Price              : {p.price_per_hour:.0f}/hr\n"
            f"Backup Triggered   : {resp.backup_triggered} (threshold={resp.threshold:.0%})"
        )

    any_meets_threshold = any(rec.meets_threshold for rec in resp.recommendations)
    print(f"Any Alternative >= {resp.threshold:.0%}: {any_meets_threshold}")
    if resp.warning:
        print(f"System Warning     : {resp.warning}")

    print("\nRanked Alternative Zones:")
    print(
        f"  {'Rank':<4} {'Zone ID':<18} {'Pred Free':<12} {'Arr Prob':<10} "
        f"{'ETA (m)':<9} {'Price':<8} {'Score':<8} {'Meets >=70%'}"
    )
    print(f"  {'-' * 82}")
    for rec in resp.recommendations:
        ev = rec.evaluation
        free_str = f"{ev.arrival.predicted_free:.1f}/{ev.arrival.capacity}"
        print(
            f"  #{rec.rank:<3} {ev.zone_id:<18} {free_str:<12} "
            f"{ev.arrival.arrival_probability:>7.2%}   "
            f"{ev.travel_time.eta_minutes:>6.2f}   "
            f"{ev.price_per_hour:>5.0f}/hr  "
            f"{rec.composite_score:>6.4f}  {rec.meets_threshold}"
        )


def main() -> None:
    bundle = train_forecast_bundle(DEFAULT_TRUTH_CSV)

    resp_1 = run_scenario_1_congested_primary(bundle)
    _print_scenario(
        "SCENARIO 1: Congested Primary Zone (ZONE-EVENT-OPEN < 70%)",
        "Primary zone uses controlled event-surge occupancy; all 5 backup zones use "
        "simulator truth.csv history + trained LightGBM forecasts.",
        resp_1,
    )

    resp_2 = run_scenario_2_all_low_availability(bundle)
    _print_scenario(
        "SCENARIO 2: Citywide Peak Congestion (All Zones < 70%)",
        "All 6 zones use simulator metadata/RMSE + real travel time & probability math "
        "with controlled near-saturation occupancy inputs.",
        resp_2,
    )


if __name__ == "__main__":
    main()
