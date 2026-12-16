"""Unit tests for the Owner/Admin Console client, analytics, and status helpers."""

from __future__ import annotations

import py_compile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from forecasting.admin_analytics import (
    build_zone_management_table,
    compute_overview_metrics,
    compute_zone_forecasts_from_history,
    compute_zone_status,
    compute_zone_utilization_summary,
    history_to_trend_dataframe,
)
from forecasting.admin_client import (
    BackendAdminClient,
    BackendApiError,
    build_manual_occupancy_payload,
    resolve_backend_url,
)
from forecasting.config import DEFAULT_TRUTH_CSV
from forecasting.service import train_forecast_bundle


def _sample_zones() -> list[dict]:
    return [
        {
            "facility_id": "FAC-1",
            "facility_name": "Central Plaza",
            "zone_id": "ZONE-1",
            "zone_type": "managed",
            "capacity": 50,
            "price_per_hour": 40.0,
            "lat": 18.5314,
            "lon": 73.8446,
            "latest": {
                "facility_id": "FAC-1",
                "zone_id": "ZONE-1",
                "timestamp": "2026-12-10T10:00:00Z",
                "zone_type": "managed",
                "capacity": 50,
                "free_low": 10,
                "free_high": 10,
                "source": "manual",
                "confidence": 0.95,
                "age_seconds": 60.0,
                "interval_level": 0.8,
            },
        },
        {
            "facility_id": "FAC-2",
            "facility_name": "North Lot",
            "zone_id": "ZONE-2",
            "zone_type": "open",
            "capacity": 100,
            "price_per_hour": 20.0,
            "lat": 18.5679,
            "lon": 73.9143,
            "latest": {
                "facility_id": "FAC-2",
                "zone_id": "ZONE-2",
                "timestamp": "2026-12-10T09:30:00Z",
                "zone_type": "open",
                "capacity": 100,
                "free_low": 70,
                "free_high": 90,
                "source": "simulator",
                "confidence": 0.60,
                "age_seconds": 300.0,
                "interval_level": 0.8,
            },
        },
        {
            "facility_id": "FAC-3",
            "facility_name": "Pending Data Lot",
            "zone_id": "ZONE-3",
            "zone_type": "open",
            "capacity": 80,
            "price_per_hour": 25.0,
            "lat": 18.51,
            "lon": 73.85,
            "latest": None,
        },
    ]


def test_compute_zone_status_online_stale_and_no_data():
    now = datetime(2026, 12, 10, 10, 5, 0, tzinfo=timezone.utc)

    # 300s elapsed + 60s anchor age = 360s <= 900s -> Online
    online = compute_zone_status(
        {"timestamp": "2026-12-10T10:00:00Z", "age_seconds": 60.0},
        now=now,
        staleness_threshold_seconds=900.0,
    )
    assert online["status"] == "Online"
    assert online["effective_age_seconds"] == pytest.approx(360.0)

    # 2100s elapsed + 300s anchor age = 2400s > 900s -> Stale
    stale = compute_zone_status(
        {"timestamp": "2026-12-10T09:30:00Z", "age_seconds": 300.0},
        now=now,
        staleness_threshold_seconds=900.0,
    )
    assert stale["status"] == "Stale"
    assert stale["effective_age_seconds"] == pytest.approx(2400.0)

    no_data = compute_zone_status(None, now=now)
    assert no_data["status"] == "No Data"
    assert no_data["last_updated"] is None

    with pytest.raises(ValueError):
        compute_zone_status(None, staleness_threshold_seconds=-1.0)


def test_overview_and_utilization_distinguish_missing_data_from_zero():
    zones = _sample_zones()
    now = datetime(2026, 12, 10, 10, 5, 0, tzinfo=timezone.utc)
    metrics = compute_overview_metrics(zones, now=now, staleness_threshold_seconds=900.0)

    # ZONE-1: cap 50, free 10 -> occ 40 (80%)
    # ZONE-2: cap 100, free_mid 80 -> occ 20 (20%)
    # ZONE-3: cap 80, latest=None -> excluded from reported_capacity (150) & utilization
    assert metrics["total_zones"] == 3
    assert metrics["zones_with_data"] == 2
    assert metrics["zones_missing_data"] == 1
    assert metrics["total_capacity"] == 230
    assert metrics["reported_capacity"] == 150
    assert metrics["estimated_occupied_slots"] == pytest.approx(60.0)
    assert metrics["estimated_free_slots"] == pytest.approx(90.0)
    assert metrics["overall_utilization_pct"] == pytest.approx(40.0)
    assert metrics["online_zones"] == 1
    assert metrics["stale_zones"] == 1
    assert metrics["no_data_zones"] == 1

    # All missing data -> None utilization instead of misleading 0%
    empty_metrics = compute_overview_metrics([zones[2]], now=now)
    assert empty_metrics["overall_utilization_pct"] is None
    assert empty_metrics["estimated_occupied_slots"] is None

    util_summary = compute_zone_utilization_summary(zones)
    assert util_summary["highest_utilization_zone"]["zone_id"] == "ZONE-1"
    assert util_summary["lowest_utilization_zone"]["zone_id"] == "ZONE-2"
    assert util_summary["zones_missing_data"] == 1

    table_df = build_zone_management_table(zones, now=now)
    z3_row = table_df[table_df["zone_id"] == "ZONE-3"].iloc[0]
    assert z3_row["status"] == "No Data"
    assert z3_row["free_range"] == "No Data"
    assert z3_row["last_updated"] == "Never"


def test_history_to_trend_dataframe():
    empty_df = history_to_trend_dataframe([])
    assert empty_df.empty
    assert "occupied_est" in empty_df.columns

    history = [
        {
            "timestamp": "2026-12-10T10:05:00Z",
            "capacity": 50,
            "free_low": 10,
            "free_high": 14,
            "source": "manual",
            "confidence": 0.9,
        },
        {
            "timestamp": "2026-12-10T10:00:00Z",
            "capacity": 50,
            "free_low": 20,
            "free_high": 20,
            "source": "camera",
            "confidence": 0.99,
        },
    ]
    trend_df = history_to_trend_dataframe(history)
    assert list(trend_df["source"]) == ["camera", "manual"]  # sorted chronologically
    assert trend_df.loc[0, "occupied_est"] == pytest.approx(30.0)
    assert trend_df.loc[1, "free_mid"] == pytest.approx(12.0)
    assert trend_df.loc[1, "utilization_pct"] == pytest.approx(76.0)


def test_build_manual_occupancy_payload_validation():
    managed_zone = {"facility_id": "FAC-1", "zone_id": "ZONE-1", "zone_type": "managed", "capacity": 50}
    ts = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)

    payload = build_manual_occupancy_payload(
        zone=managed_zone,
        free_low=12,
        free_high=12,
        confidence=1.0,
        timestamp=ts,
    )
    assert payload == {
        "facility_id": "FAC-1",
        "zone_id": "ZONE-1",
        "timestamp": "2026-12-10T10:00:00Z",
        "zone_type": "managed",
        "capacity": 50,
        "free_low": 12,
        "free_high": 12,
        "source": "manual",
        "confidence": 1.0,
        "age_seconds": 0.0,
        "interval_level": 0.8,
    }

    with pytest.raises(ValueError, match="Bounds violation"):
        build_manual_occupancy_payload(zone=managed_zone, free_low=-1, free_high=5, confidence=0.9)

    with pytest.raises(ValueError, match="Bounds violation"):
        build_manual_occupancy_payload(zone=managed_zone, free_low=20, free_high=10, confidence=0.9)

    with pytest.raises(ValueError, match="Bounds violation"):
        build_manual_occupancy_payload(zone=managed_zone, free_low=10, free_high=51, confidence=0.9)

    with pytest.raises(ValueError, match="free_low must equal free_high"):
        build_manual_occupancy_payload(zone=managed_zone, free_low=10, free_high=15, confidence=1.0)

    with pytest.raises(ValueError, match="integers"):
        build_manual_occupancy_payload(zone=managed_zone, free_low=True, free_high=10, confidence=0.8)  # type: ignore[arg-type]


def test_backend_admin_client_mocked_and_errors(monkeypatch):
    monkeypatch.setenv("PARKING_BACKEND_URL", "http://example-parking:9000/")
    assert resolve_backend_url() == "http://example-parking:9000"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/zones":
            return httpx.Response(200, json=_sample_zones())
        if request.url.path == "/zones/ZONE-1/occupancy":
            return httpx.Response(200, json=[_sample_zones()[0]["latest"]])
        if request.url.path == "/occupancy" and request.method == "POST":
            body = request.content.decode()
            if "BAD-ZONE" in body:
                return httpx.Response(404, json={"detail": "Unknown zone"})
            return httpx.Response(201, json={"zone_id": "ZONE-1", "source": "manual"})
        if request.url.path == "/occupancy/batch" and request.method == "POST":
            return httpx.Response(201, json={"stored": 1})
        return httpx.Response(404, json={"detail": "Not found"})

    client = BackendAdminClient(
        base_url="http://mockserver",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.check_health()["online"] is True
    assert len(client.list_zones()) == 3
    assert len(client.get_zone_history("ZONE-1", limit=50)) == 1
    assert client.post_occupancy({"zone_id": "ZONE-1"})["source"] == "manual"
    assert client.post_occupancy_batch([{"zone_id": "ZONE-1"}])["stored"] == 1

    with pytest.raises(BackendApiError) as exc_info:
        client.post_occupancy({"zone_id": "BAD-ZONE"})
    assert exc_info.value.status_code == 404

    # Connection failure on health check returns offline cleanly without raising
    def broken_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    broken_client = BackendAdminClient(
        base_url="http://unreachable",
        client=httpx.Client(transport=httpx.MockTransport(broken_handler)),
    )
    health = broken_client.check_health()
    assert health["online"] is False
    assert health["status"] == "unreachable"
    with pytest.raises(BackendApiError):
        broken_client.list_zones()


def test_admin_console_compiles_and_forecast_helper():
    console_path = Path(__file__).resolve().parents[1] / "admin_console.py"
    py_compile.compile(str(console_path), doraise=True)

    if not DEFAULT_TRUTH_CSV.exists():
        pytest.skip("Simulator truth.csv not generated")

    bundle = train_forecast_bundle(DEFAULT_TRUTH_CSV)
    zone = {
        "facility_id": "FAC-CENTRAL",
        "zone_id": "ZONE-LEVEL-1",
        "zone_type": "managed",
        "capacity": 50,
        "latest": {
            "facility_id": "FAC-CENTRAL",
            "zone_id": "ZONE-LEVEL-1",
            "timestamp": "2026-11-13T14:00:00Z",
            "zone_type": "managed",
            "capacity": 50,
            "free_low": 35,
            "free_high": 35,
            "source": "manual",
            "confidence": 0.95,
            "age_seconds": 0.0,
            "interval_level": 0.8,
        },
    }
    res = compute_zone_forecasts_from_history(bundle, zone, [zone["latest"]])
    assert res is not None
    assert set(res["predicted_free_by_horizon"].keys()) == {15, 30, 60}
