"""Unit tests for travel time, arrival probability, backup ranking, and service integration."""

from __future__ import annotations

import math

import httpx
import pandas as pd
import pytest

from forecasting.arrival import (
    estimate_arrival_probability,
    interpolate_horizon_value,
    observation_sigma_from_interval,
)
from forecasting.config import DEFAULT_TRUTH_CSV
from forecasting.recommend import ZoneEvaluation, rank_backup_zones
from forecasting.service import (
    build_demo_zone_snapshots_from_simulator,
    recommend_from_zone_snapshots,
    train_forecast_bundle,
)
from forecasting.travel_time import TravelTimeResult, estimate_travel_time, haversine_km


def test_haversine_calculation():
    assert haversine_km(18.5314, 73.8446, 18.5314, 73.8446) == pytest.approx(0.0)
    # Approx 111.19 km per degree of latitude
    dist = haversine_km(0.0, 0.0, 1.0, 0.0)
    assert dist == pytest.approx(111.195, abs=0.1)


def test_travel_time_missing_api_key_fallback(monkeypatch):
    monkeypatch.delenv("ORS_API_KEY", raising=False)
    res = estimate_travel_time(18.5314, 73.8446, 18.5679, 73.9143)
    assert res.source == "haversine_fallback"
    assert res.fallback_reason == "missing_api_key"
    expected_dist = haversine_km(18.5314, 73.8446, 18.5679, 73.9143)
    assert res.distance_km == pytest.approx(expected_dist, abs=0.01)
    assert res.eta_minutes == pytest.approx((expected_dist / 30.0) * 60.0, abs=0.05)


def test_travel_time_ors_success_mocked():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "fake-test-key"
        return httpx.Response(
            200,
            json={"routes": [{"summary": {"distance": 4500.0, "duration": 720.0}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = estimate_travel_time(
        18.5314,
        73.8446,
        18.5679,
        73.9143,
        api_key="fake-test-key",
        client=client,
    )
    assert res.source == "ors"
    assert res.fallback_reason is None
    assert res.distance_km == pytest.approx(4.5)
    assert res.eta_minutes == pytest.approx(12.0)


def test_travel_time_ors_failure_falls_back_to_haversine():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream down"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = estimate_travel_time(
        18.5314,
        73.8446,
        18.5679,
        73.9143,
        api_key="fake-test-key",
        client=client,
    )
    assert res.source == "haversine_fallback"
    assert res.fallback_reason is not None and res.fallback_reason.startswith("ors_unavailable")
    assert res.eta_minutes > 0.0


def test_horizon_interpolation_and_60m_cap():
    forecasts = {15: 20.0, 30: 35.0, 60: 50.0}
    val_0, cap_0 = interpolate_horizon_value(10.0, forecasts, eta_minutes=0.0)
    assert val_0 == pytest.approx(10.0)
    assert cap_0 is False

    val_22, cap_22 = interpolate_horizon_value(10.0, forecasts, eta_minutes=22.5)
    assert val_22 == pytest.approx(27.5)
    assert cap_22 is False

    val_90, cap_90 = interpolate_horizon_value(10.0, forecasts, eta_minutes=90.0)
    assert val_90 == pytest.approx(50.0)
    assert cap_90 is True


def test_arrival_probability_and_edge_cases():
    # Zero uncertainty -> deterministic exact check
    res_det_ok = estimate_arrival_probability(
        zone_id="ZONE-A",
        capacity=50,
        current_occupied=40,
        forecasts_by_horizon={15: 40.0, 30: 40.0, 60: 40.0},
        rmse_by_horizon={15: 0.0, 30: 0.0, 60: 0.0},
        eta_minutes=15.0,
        free_low=10,
        free_high=10,
        min_free_slots=1,
    )
    assert res_det_ok.sigma_total == 0.0
    assert res_det_ok.arrival_probability == 1.0

    res_det_full = estimate_arrival_probability(
        zone_id="ZONE-A",
        capacity=50,
        current_occupied=50,
        forecasts_by_horizon={15: 50.0, 30: 50.0, 60: 50.0},
        rmse_by_horizon={15: 0.0, 30: 0.0, 60: 0.0},
        eta_minutes=15.0,
        free_low=0,
        free_high=0,
        min_free_slots=1,
    )
    assert res_det_full.arrival_probability == 0.0

    # Quadrature check: avoids linear double-counting of obs + forecast uncertainty
    sigma_obs = observation_sigma_from_interval(10.0, 18.0, interval_level=0.80)
    assert sigma_obs == pytest.approx(8.0 / (2.0 * 1.38))

    res_unc = estimate_arrival_probability(
        zone_id="ZONE-A",
        capacity=50,
        current_occupied=45,
        forecasts_by_horizon={15: 48.0, 30: 49.0, 60: 50.0},
        rmse_by_horizon={15: 2.0, 30: 3.0, 60: 4.0},
        eta_minutes=75.0,
        free_low=1,
        free_high=9,
        min_free_slots=1,
    )
    assert res_unc.horizon_capped is True
    assert res_unc.sigma_total == pytest.approx(math.hypot(sigma_obs, 4.0), abs=1e-3)
    assert 0.0 <= res_unc.arrival_probability <= 1.0

    # min_free_slots > capacity -> impossible (0.0)
    res_impossible = estimate_arrival_probability(
        zone_id="ZONE-A",
        capacity=10,
        current_occupied=0,
        forecasts_by_horizon={15: 0.0, 30: 0.0, 60: 0.0},
        rmse_by_horizon={15: 1.0, 30: 1.0, 60: 1.0},
        eta_minutes=15.0,
        min_free_slots=11,
    )
    assert res_impossible.arrival_probability == 0.0


def _make_eval(
    zone_id: str,
    prob: float,
    eta: float,
    price: float | None,
    capacity: int = 50,
    pred_free: float = 10.0,
) -> ZoneEvaluation:
    from forecasting.arrival import ArrivalProbabilityResult

    travel = TravelTimeResult(
        origin_lat=18.5,
        origin_lon=73.8,
        dest_lat=18.51,
        dest_lon=73.81,
        distance_km=round(eta * 0.5, 2),
        eta_minutes=eta,
        source="haversine_fallback",
        fallback_reason="missing_api_key",
    )
    arrival = ArrivalProbabilityResult(
        zone_id=zone_id,
        eta_minutes=eta,
        horizon_capped=False,
        predicted_occupied=capacity - pred_free,
        predicted_free=pred_free,
        capacity=capacity,
        min_free_slots=1,
        sigma_obs=0.0,
        sigma_forecast=2.0,
        sigma_total=2.0,
        arrival_probability=prob,
    )
    return ZoneEvaluation(
        facility_id=f"FAC-{zone_id}",
        facility_name=f"Facility {zone_id}",
        zone_id=zone_id,
        zone_type="managed",
        price_per_hour=price,
        travel_time=travel,
        arrival=arrival,
    )


def test_backup_exclusion_threshold_and_ranking():
    evaluations = [
        _make_eval("PRIMARY", prob=0.55, eta=5.0, price=20.0, pred_free=1.0),
        _make_eval("BACKUP-RISKY", prob=0.40, eta=3.0, price=10.0, pred_free=0.2),
        _make_eval("BACKUP-FAR-EXPENSIVE", prob=0.95, eta=20.0, price=50.0, pred_free=20.0),
        _make_eval("BACKUP-BEST", prob=0.92, eta=8.0, price=20.0, pred_free=15.0),
    ]
    resp = rank_backup_zones(evaluations, primary_zone_id="PRIMARY", threshold=0.70)

    assert resp.backup_triggered is True
    assert resp.all_low_probability is False
    assert resp.warning is None
    assert resp.primary_zone is not None and resp.primary_zone.zone_id == "PRIMARY"

    ranked_ids = [r.evaluation.zone_id for r in resp.recommendations]
    assert "PRIMARY" not in ranked_ids
    # Safe >=0.70 options must beat risky option even though risky is closer/cheaper;
    # among safe options, BACKUP-BEST wins on composite (ETA=8m, price=20 vs ETA=20m, price=50).
    assert ranked_ids == ["BACKUP-BEST", "BACKUP-FAR-EXPENSIVE", "BACKUP-RISKY"]

    # Above threshold -> backup_triggered is False
    ok_evals = [
        _make_eval("PRIMARY", prob=0.88, eta=5.0, price=20.0, pred_free=10.0),
        _make_eval("BACKUP-1", prob=0.90, eta=10.0, price=20.0, pred_free=12.0),
    ]
    resp_ok = rank_backup_zones(ok_evals, primary_zone_id="PRIMARY", threshold=0.70)
    assert resp_ok.backup_triggered is False


def test_all_low_probability_emits_warning():
    evaluations = [
        _make_eval("PRIMARY", prob=0.35, eta=5.0, price=30.0, pred_free=0.0),
        _make_eval("BACKUP-1", prob=0.50, eta=10.0, price=20.0, pred_free=0.5),
        _make_eval("BACKUP-2", prob=0.45, eta=8.0, price=40.0, pred_free=0.3),
    ]
    resp = rank_backup_zones(evaluations, primary_zone_id="PRIMARY", threshold=0.70)
    assert resp.backup_triggered is True
    assert resp.all_low_probability is True
    assert resp.warning is not None
    assert "70%" in resp.warning


def test_service_handles_multiple_candidate_zones(monkeypatch):
    monkeypatch.delenv("ORS_API_KEY", raising=False)
    if not DEFAULT_TRUTH_CSV.exists():
        pytest.skip("Simulator truth.csv not generated")

    bundle = train_forecast_bundle(DEFAULT_TRUTH_CSV)
    zones, histories = build_demo_zone_snapshots_from_simulator(
        DEFAULT_TRUTH_CSV,
        origin_timestamp="2026-11-13T14:00:00Z",
    )
    resp = recommend_from_zone_snapshots(
        bundle=bundle,
        zones=zones,
        driver_lat=18.6600,
        driver_lon=73.8800,
        histories_by_zone=histories,
        primary_zone_id="ZONE-EVENT-OPEN",
    )
    assert resp.primary_zone is not None
    assert resp.primary_zone.zone_id == "ZONE-EVENT-OPEN"
    # 6 simulator zones total -> 1 primary + 5 ranked backup alternatives
    assert len(resp.recommendations) == 5
    assert all(r.evaluation.zone_id != "ZONE-EVENT-OPEN" for r in resp.recommendations)
    assert all(r.evaluation.travel_time.source == "haversine_fallback" for r in resp.recommendations)


def test_preference_rankings_and_default_preserved():
    evaluations = [
        _make_eval("PRIMARY", prob=0.50, eta=2.0, price=30.0, pred_free=0.5),
        _make_eval("ZONE-A", prob=0.90, eta=5.0, price=50.0, pred_free=12.0),
        _make_eval("ZONE-B", prob=0.95, eta=10.0, price=20.0, pred_free=18.0),
        _make_eval("ZONE-C", prob=0.75, eta=3.0, price=40.0, pred_free=5.0),
    ]

    resp_closest = rank_backup_zones(
        evaluations, primary_zone_id="PRIMARY", preference="closest"
    )
    assert resp_closest.backup_triggered is True
    assert resp_closest.preference == "closest"
    assert [r.evaluation.zone_id for r in resp_closest.recommendations] == [
        "ZONE-C",
        "ZONE-A",
        "ZONE-B",
    ]

    resp_cheapest = rank_backup_zones(
        evaluations, primary_zone_id="PRIMARY", preference="cheapest"
    )
    assert resp_cheapest.preference == "cheapest"
    assert [r.evaluation.zone_id for r in resp_cheapest.recommendations] == [
        "ZONE-B",
        "ZONE-C",
        "ZONE-A",
    ]

    resp_avail = rank_backup_zones(
        evaluations, primary_zone_id="PRIMARY", preference="highest_availability"
    )
    assert resp_avail.preference == "highest_availability"
    assert [r.evaluation.zone_id for r in resp_avail.recommendations] == [
        "ZONE-B",
        "ZONE-A",
        "ZONE-C",
    ]

    # Default (preference=None) preserves original weighted balanced ranking (0.60 / 0.25 / 0.15)
    resp_default = rank_backup_zones(evaluations, primary_zone_id="PRIMARY")
    resp_balanced = rank_backup_zones(
        evaluations, primary_zone_id="PRIMARY", preference="balanced"
    )
    assert resp_default.preference == "balanced"
    assert [r.evaluation.zone_id for r in resp_default.recommendations] == [
        r.evaluation.zone_id for r in resp_balanced.recommendations
    ]
    assert [r.evaluation.zone_id for r in resp_default.recommendations] == [
        "ZONE-C",
        "ZONE-B",
        "ZONE-A",
    ]
    assert all(r.evaluation.zone_id != "PRIMARY" for r in resp_default.recommendations)

    with pytest.raises(ValueError, match="Unsupported preference"):
        rank_backup_zones(evaluations, preference="fastest_and_free")


def test_missing_or_invalid_price_and_eta_handled_safely():
    evaluations = [
        _make_eval("MISSING-PRICE", prob=0.90, eta=4.0, price=None, pred_free=12.0),
        _make_eval("NEGATIVE-PRICE", prob=0.90, eta=4.0, price=-10.0, pred_free=12.0),
        _make_eval("VALID-PAID", prob=0.85, eta=6.0, price=25.0, pred_free=10.0),
        _make_eval("BAD-ETA", prob=0.95, eta=float("nan"), price=15.0, pred_free=15.0),
    ]

    # Missing/negative prices must NOT be treated as 0/hr and beat VALID-PAID under cheapest
    resp_cheap = rank_backup_zones(evaluations, preference="cheapest")
    cheap_ids = [r.evaluation.zone_id for r in resp_cheap.recommendations]
    assert cheap_ids[0] == "BAD-ETA"  # valid price=15.0
    assert cheap_ids[1] == "VALID-PAID"  # valid price=25.0
    assert set(cheap_ids[2:]) == {"MISSING-PRICE", "NEGATIVE-PRICE"}
    for rec in resp_cheap.recommendations[2:]:
        assert rec.price_score == 0.0
        assert "price=unavailable" in rec.reason

    # Invalid/NaN ETA must NOT beat valid ETAs under closest
    resp_close = rank_backup_zones(evaluations, preference="closest")
    close_ids = [r.evaluation.zone_id for r in resp_close.recommendations]
    assert close_ids[-1] == "BAD-ETA"
    assert resp_close.recommendations[-1].travel_time_score == 0.0
    assert "ETA=unavailable" in resp_close.recommendations[-1].reason


def test_service_missing_price_and_invalid_coords_safe(monkeypatch):
    monkeypatch.delenv("ORS_API_KEY", raising=False)
    if not DEFAULT_TRUTH_CSV.exists():
        pytest.skip("Simulator truth.csv not generated")

    bundle = train_forecast_bundle(DEFAULT_TRUTH_CSV)
    zones, histories = build_demo_zone_snapshots_from_simulator(
        DEFAULT_TRUTH_CSV,
        origin_timestamp="2026-11-13T14:00:00Z",
    )
    # Remove price from one zone and corrupt coordinates on another
    zones[0]["price_per_hour"] = None
    zones[1]["lat"] = None

    resp = recommend_from_zone_snapshots(
        bundle=bundle,
        zones=zones,
        driver_lat=18.6600,
        driver_lon=73.8800,
        histories_by_zone=histories,
        preference="cheapest",
    )
    assert any(zid == zones[1]["zone_id"] and "coordinates" in why for zid, why in resp.skipped_zones)
    missing_price_rec = next(
        r for r in resp.recommendations if r.evaluation.zone_id == zones[0]["zone_id"]
    )
    assert missing_price_rec.evaluation.price_per_hour is None
    assert missing_price_rec.rank == len(resp.recommendations)

