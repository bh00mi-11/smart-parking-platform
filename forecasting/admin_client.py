"""HTTP client and validated OccupancyUpdate builder for the Owner/Admin Console."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import httpx

from .config import BACKEND_URL_ENV, DEFAULT_BACKEND_URL


class BackendApiError(RuntimeError):
    """Raised when the backend API returns an error status or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def resolve_backend_url(override_url: str | None = None) -> str:
    """Resolve backend base URL from override, environment, or local default."""
    if override_url and override_url.strip():
        return override_url.strip().rstrip("/")
    env_url = os.getenv(BACKEND_URL_ENV) or os.getenv("BACKEND_URL") or DEFAULT_BACKEND_URL
    return env_url.strip().rstrip("/")


def build_manual_occupancy_payload(
    *,
    zone: Mapping[str, Any],
    free_low: int,
    free_high: int,
    confidence: float,
    source: str = "manual",
    interval_level: float = 0.8,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Validate inputs and construct a contract-compliant OccupancyUpdate payload."""
    if isinstance(free_low, bool) or isinstance(free_high, bool):
        raise ValueError("free_low and free_high must be integers, not booleans.")
    if not isinstance(free_low, int) or not isinstance(free_high, int):
        raise ValueError("free_low and free_high must be integers.")

    capacity = int(zone["capacity"])
    zone_type = str(zone["zone_type"])
    facility_id = str(zone["facility_id"])
    zone_id = str(zone["zone_id"])

    if capacity < 1:
        raise ValueError(f"Zone capacity must be >= 1, got {capacity}.")
    if not (0 <= free_low <= free_high <= capacity):
        raise ValueError(
            f"Bounds violation: 0 <= free_low ({free_low}) <= free_high ({free_high}) "
            f"<= capacity ({capacity}) is required."
        )
    if not (0.0 <= float(confidence) <= 1.0):
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence}.")
    if not (0.0 < float(interval_level) <= 1.0):
        raise ValueError(f"interval_level must be in (0.0, 1.0], got {interval_level}.")
    if source not in ("manual", "simulator", "camera"):
        raise ValueError(f"Invalid source '{source}'. Expected 'manual', 'simulator', or 'camera'.")

    # Matches vision/src/schemas.py exact collapse rule for fresh managed observations.
    if zone_type == "managed" and float(confidence) >= 0.999 and free_low != free_high:
        raise ValueError(
            "For managed zones with confidence >= 0.999 and age_seconds=0, "
            "free_low must equal free_high (or lower confidence below 0.999 for a range)."
        )

    ts = timestamp or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    ts_utc = ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "facility_id": facility_id,
        "zone_id": zone_id,
        "timestamp": ts_utc,
        "zone_type": zone_type,
        "capacity": capacity,
        "free_low": int(free_low),
        "free_high": int(free_high),
        "source": source,
        "confidence": round(float(confidence), 4),
        "age_seconds": 0.0,
        "interval_level": float(interval_level),
    }


class BackendAdminClient:
    """Thin HTTP client reusing existing Smart Parking backend endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = resolve_backend_url(base_url)
        self.timeout_seconds = timeout_seconds
        self._injected_client = client

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any | None = None,
    ) -> Any:
        has_client_base = self._injected_client is not None and bool(
            str(getattr(self._injected_client, "base_url", ""))
        )
        url = path if has_client_base else f"{self.base_url}{path}"
        try:
            if self._injected_client is not None:
                resp = self._injected_client.request(method, url, params=params, json=json)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as http_client:
                    resp = http_client.request(method, url, params=params, json=json)
        except httpx.HTTPError as exc:
            raise BackendApiError(f"Could not connect to backend at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            detail = resp.text.strip()
            try:
                parsed = resp.json()
                if isinstance(parsed, dict) and "detail" in parsed:
                    detail = str(parsed["detail"])
            except ValueError:
                pass
            raise BackendApiError(
                f"Backend returned HTTP {resp.status_code}: {detail or resp.reason_phrase}",
                status_code=resp.status_code,
            )

        return resp.json()

    def check_health(self) -> dict[str, Any]:
        """Call GET /health and return connection status without raising."""
        try:
            payload = self._request("GET", "/health")
            return {
                "online": payload.get("status") == "ok",
                "status": payload.get("status", "unknown"),
                "error": None,
            }
        except BackendApiError as exc:
            return {
                "online": False,
                "status": "unreachable",
                "error": str(exc),
            }

    def list_zones(self, zone_type: str | None = None) -> list[dict[str, Any]]:
        """Fetch approved zones and latest OccupancyUpdate via GET /zones."""
        params = {"zone_type": zone_type} if zone_type else None
        data = self._request("GET", "/zones", params=params)
        if not isinstance(data, list):
            raise BackendApiError("Unexpected response format from GET /zones (expected list).")
        return data

    def get_zone_history(self, zone_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch historical OccupancyUpdate records via GET /zones/{zone_id}/occupancy."""
        data = self._request("GET", f"/zones/{zone_id}/occupancy", params={"limit": int(limit)})
        if not isinstance(data, list):
            raise BackendApiError("Unexpected response format from zone occupancy history.")
        return data

    def post_occupancy(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Submit a manual OccupancyUpdate via POST /occupancy."""
        data = self._request("POST", "/occupancy", json=dict(payload))
        if not isinstance(data, dict):
            raise BackendApiError("Unexpected response format from POST /occupancy.")
        return data

    def post_occupancy_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        broadcast: bool = True,
    ) -> dict[str, Any]:
        """Submit batch OccupancyUpdate payloads via POST /occupancy/batch."""
        data = self._request(
            "POST",
            "/occupancy/batch",
            params={"broadcast": str(broadcast).lower()},
            json=[dict(item) for item in items],
        )
        if not isinstance(data, dict):
            raise BackendApiError("Unexpected response format from POST /occupancy/batch.")
        return data
