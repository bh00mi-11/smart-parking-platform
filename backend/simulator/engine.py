"""Parking simulator. Emits OccupancyUpdate (source="simulator") and CheckInEvent
exactly as in docs/api_contract.md, plus a separate ground-truth table.

Same constants as vision/src/fusion.py FusionConfig so the two stay comparable:
R managed 0.90, R open 0.88, tau 600 s, z80 1.38, drift 3 slots^2 per minute.
Camera error for managed zones comes from vision/outputs/camera_noise.json.
"""
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from vision.src.schemas import CheckInEvent, OccupancyUpdate

from .zones import ZONES, ZoneSpec

TZ_OFFSET_H = 5.5  # rush hours follow Indian local time; timestamps stay UTC
R = {"managed": 0.90, "open": 0.88}
TAU = 600.0
Z80 = 1.38
DRIFT_VAR_PER_MIN = 3.0
SIGMA_OPEN = 4.0
SIGMA_MANAGED_MIN = 0.3
APP_SHARE = 0.27  # fraction of real arrivals/departures that produce a check-in event

NOISE_PATH = Path(__file__).resolve().parents[2] / "vision" / "outputs" / "camera_noise.json"
DEFAULT_NOISE = {
    "PUCPR": {"bias_mean_error": 4.3117, "std_deviation": 18.5653},
    "UFPR04": {"bias_mean_error": -0.0584, "std_deviation": 0.2608},
    "UFPR05": {"bias_mean_error": 0.0909, "std_deviation": 0.628},
}


def load_noise(path: Path = NOISE_PATH) -> dict:
    try:
        return json.loads(path.read_text())["lots"]
    except Exception:
        return DEFAULT_NOISE


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bump(h: float, mu: float, sd: float) -> float:
    return math.exp(-((h - mu) ** 2) / (2 * sd * sd))


def _base_fraction(profile: str, h: float, weekend: bool) -> float:
    if profile == "commuter":
        if weekend:
            return 0.05 + 0.15 * _bump(h, 13, 3)
        return 0.08 + 0.52 * _bump(h, 10, 1.8) + 0.40 * _bump(h, 14.5, 2.2)
    if profile == "leisure":
        if weekend:
            return 0.08 + 0.72 * _bump(h, 17, 3.5)
        return 0.06 + 0.40 * _bump(h, 18, 2.5)
    return 0.05 + 0.10 * _bump(h, 13, 4)  # event venue baseline


def truth_occupied(z: ZoneSpec, t: datetime, seed: int):
    """Ground-truth occupied count and event flag at UTC time t."""
    local = t + timedelta(hours=TZ_OFFSET_H)
    h = local.hour + local.minute / 60
    f = _base_fraction(z.profile, h, local.weekday() >= 5)
    event = local.weekday() in z.event_weekdays and z.event_hours[0] <= h <= z.event_hours[1]
    if event:
        mid = (z.event_hours[0] + z.event_hours[1]) / 2
        f += z.event_boost * _bump(h, mid, (z.event_hours[1] - z.event_hours[0]) / 4)
    f += random.Random(f"{seed}|{z.zone_id}|{int(t.timestamp() // 300)}").gauss(0, 0.025)
    f = min(0.98, max(0.02, f))
    return round(f * z.capacity), event


class Simulator:
    def __init__(self, specs=ZONES, seed: int = 42):
        self.specs, self.seed, self.noise = list(specs), seed, load_noise()
        self.state = {z.zone_id: {"t": None, "occ": 0, "sig": 0.0, "prev": None,
                                  "rng": random.Random(f"{seed}|{z.zone_id}|obs")} for z in self.specs}

    def step(self, t: datetime, step_min: int = 5):
        """Advance to UTC time t. Returns (updates, checkins, truth_rows) as plain dicts."""
        updates, checkins, truths = [], [], []
        for z in self.specs:
            occ, event = truth_occupied(z, t, self.seed)
            s = self.state[z.zone_id]
            rng = s["rng"]
            if s["t"] is None or (t - s["t"]).total_seconds() >= z.anchor_min * 60:
                s["t"] = t  # a fresh observation
                if z.zone_type == "managed":
                    n = self.noise.get(z.noise_lot or "", {})
                    std = n.get("std_deviation", SIGMA_MANAGED_MIN)
                    obs = occ + rng.gauss(n.get("bias_mean_error", 0.0), std)
                    s["sig"] = max(SIGMA_MANAGED_MIN, std)
                else:
                    obs = occ + rng.gauss(0.0, SIGMA_OPEN)
                    s["sig"] = SIGMA_OPEN
                s["occ"] = min(z.capacity, max(0, round(obs)))
            age = (t - s["t"]).total_seconds()
            centre = z.capacity - s["occ"]
            hw = round(Z80 * math.sqrt(s["sig"] ** 2 + DRIFT_VAR_PER_MIN * age / 60))
            updates.append(OccupancyUpdate(
                facility_id=z.facility_id, zone_id=z.zone_id, timestamp=t, zone_type=z.zone_type,
                capacity=z.capacity, free_low=max(0, centre - hw), free_high=min(z.capacity, centre + hw),
                source="simulator", confidence=round(R[z.zone_type] * math.exp(-age / TAU), 3),
                age_seconds=age, interval_level=0.8).model_dump(mode="json"))
            if s["prev"] is not None:
                d = occ - s["prev"]
                turn = rng.randint(0, max(1, z.capacity // 40))
                for typ, n in (("in", max(d, 0) + turn), ("out", max(-d, 0) + turn)):
                    for _ in range(n):
                        if rng.random() < APP_SHARE:
                            checkins.append(CheckInEvent(
                                zone_id=z.zone_id, timestamp=t - timedelta(seconds=rng.uniform(0, step_min * 60)),
                                type=typ, user_id=f"U-{rng.randrange(16 ** 5):05x}").model_dump(mode="json"))
            s["prev"] = occ
            local = t + timedelta(hours=TZ_OFFSET_H)
            truths.append({"timestamp": iso(t), "facility_id": z.facility_id, "zone_id": z.zone_id,
                           "zone_type": z.zone_type, "capacity": z.capacity, "occupied": occ,
                           "free": z.capacity - occ, "event_flag": int(event),
                           "weekday": local.weekday(), "hour_local": round(local.hour + local.minute / 60, 2)})
        return updates, checkins, truths
