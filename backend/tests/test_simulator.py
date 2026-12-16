from datetime import datetime, timedelta, timezone

from vision.src.schemas import CheckInEvent, OccupancyUpdate

from backend.simulator.engine import Simulator


def run(days, seed=42, start="2026-11-02"):  # 2026-11-02 is a Monday
    sim = Simulator(seed=seed)
    t = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    ups, cks, trs = [], [], []
    for _ in range(days * 288):
        u, c, tr = sim.step(t)
        ups += u; cks += c; trs += tr
        t += timedelta(minutes=5)
    return ups, cks, trs


def test_rows_follow_contract():
    ups, cks, _ = run(3)
    assert len(ups) == 3 * 288 * 6
    for u in ups:
        OccupancyUpdate(**u)  # validates 0 <= low <= high <= capacity
        assert u["source"] == "simulator"
        assert u["timestamp"].endswith("Z")
    for c in cks[:200]:
        CheckInEvent(**c)
    assert cks


def test_deterministic():
    assert run(1, seed=7)[0] == run(1, seed=7)[0]
    assert run(1, seed=7)[0] != run(1, seed=8)[0]


def test_managed_fresh_is_exact_and_open_is_wide():
    ups, _, _ = run(2)
    fresh = [u for u in ups if u["zone_id"] == "ZONE-LEVEL-1" and u["age_seconds"] == 0]
    assert fresh and all(u["free_low"] == u["free_high"] for u in fresh)
    old_open = [u for u in ups if u["zone_id"] == "ZONE-OPEN-SURFACE" and u["age_seconds"] >= 1500]
    assert old_open and sum(u["free_high"] - u["free_low"] for u in old_open) / len(old_open) > 8
    ages = [u["age_seconds"] for u in ups if u["zone_id"] == "ZONE-OPEN-SURFACE"]
    confs = [u["confidence"] for u in ups if u["zone_id"] == "ZONE-OPEN-SURFACE"]
    assert max(ages) > 0 and min(confs) < max(confs)


def test_rush_hour_weekend_and_event_patterns():
    _, _, trs = run(7)
    def mean(zone, pred):
        v = [r["occupied"] / r["capacity"] for r in trs if r["zone_id"] == zone and pred(r)]
        return sum(v) / len(v)
    # commuter lot: weekday morning peak (local 10:00) >> night, weekday > weekend
    assert mean("ZONE-LEVEL-1", lambda r: r["weekday"] < 5 and 9.5 <= r["hour_local"] <= 10.5) > \
        mean("ZONE-LEVEL-1", lambda r: r["hour_local"] < 4) + 0.4
    assert mean("ZONE-LEVEL-1", lambda r: r["weekday"] < 5 and 9.5 <= r["hour_local"] <= 10.5) > \
        mean("ZONE-LEVEL-1", lambda r: r["weekday"] >= 5 and 9.5 <= r["hour_local"] <= 10.5)
    # leisure mall: weekend evening > weekday evening
    assert mean("ZONE-MALL-ROOF", lambda r: r["weekday"] >= 5 and 16 <= r["hour_local"] <= 18) > \
        mean("ZONE-MALL-ROOF", lambda r: r["weekday"] < 5 and 16 <= r["hour_local"] <= 18)
    # stadium: event evening surges well above the same hour without event
    ev = mean("ZONE-EVENT-OPEN", lambda r: r["event_flag"] == 1 and 19 <= r["hour_local"] <= 20)
    no = mean("ZONE-EVENT-OPEN", lambda r: r["event_flag"] == 0 and 19 <= r["hour_local"] <= 20)
    assert ev > 0.7 and no < 0.3
