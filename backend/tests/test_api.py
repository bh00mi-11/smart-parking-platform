from datetime import datetime, timezone

from fastapi.testclient import TestClient

from backend.app.main import app


def upd(**kw):
    d = dict(facility_id="FAC-CENTRAL", zone_id="ZONE-LEVEL-1", timestamp="2026-11-03T21:30:00Z",
             zone_type="managed", capacity=50, free_low=12, free_high=12, source="camera",
             confidence=0.9, age_seconds=4.0, interval_level=0.8)
    d.update(kw)
    return d


def test_flow():
    with TestClient(app) as c:  # runs lifespan: creates tables and seeds demo zones
        assert c.get("/health").json() == {"status": "ok"}
        zones = c.get("/zones").json()
        assert len(zones) == 9 and all(z["latest"] is None for z in zones)

        with c.websocket_connect("/ws/occupancy?zone_id=ZONE-LEVEL-1") as ws:
            r = c.post("/occupancy", json=upd())
            assert r.status_code == 201
            assert ws.receive_json()["free_low"] == 12  # pushed live
            c.post("/occupancy", json=upd(zone_id="ZONE-LEVEL-2", capacity=40, free_low=5, free_high=5))
            c.post("/occupancy", json=upd(timestamp="2026-11-03T21:35:00Z", free_low=10, free_high=10, source="manual"))
            assert ws.receive_json()["source"] == "manual"  # other zone was filtered out

        z = {x["zone_id"]: x for x in c.get("/zones").json()}
        assert z["ZONE-LEVEL-1"]["latest"]["free_low"] == 10  # newest wins
        assert z["ZONE-LEVEL-1"]["latest"]["timestamp"].endswith("Z")
        assert len(c.get("/zones/ZONE-LEVEL-1/occupancy").json()) == 2

        assert c.post("/occupancy", json=upd(zone_id="NOPE")).status_code == 404
        assert c.post("/occupancy", json=upd(capacity=99, free_low=1, free_high=1)).status_code == 409
        assert c.post("/occupancy", json=upd(free_low=9, free_high=5)).status_code == 422  # contract bounds
        e = dict(zone_id="ZONE-LEVEL-1", timestamp="2026-11-03T21:31:00Z", type="in", user_id="U-1")
        assert c.post("/checkins", json=e).status_code == 201
        assert c.post("/checkins", json={**e, "zone_id": "NOPE"}).status_code == 404

        near = c.get("/zones", params={"lat": 18.5314, "lon": 73.8446, "radius_km": 1}).json()
        assert [x["zone_id"] for x in near][:2] == ["ZONE-LEVEL-1", "ZONE-LEVEL-2"]
        assert c.get("/zones", params={"zone_type": "open"}).json()[0]["zone_type"] == "open"


def test_from_frame(monkeypatch):
    from vision.src.schemas import OccupancyUpdate
    import backend.app.routes as routes

    async def fake(data, filename, zone_config):
        return OccupancyUpdate(**upd(facility_id="FAC-PUCPR", zone_id="ZONE-PUCPR", capacity=100,
                                     free_low=30, free_high=30, source="camera"))
    monkeypatch.setattr(routes, "frame_to_update", fake)
    with TestClient(app) as c:
        files = {"image": ("f.jpg", b"fakebytes", "image/jpeg")}
        r = c.post("/occupancy/from-frame", files=files, data={"zone_config": "{}"})
        assert r.status_code == 201 and r.json()["source"] == "camera"
        z = {x["zone_id"]: x for x in c.get("/zones").json()}
        assert z["ZONE-PUCPR"]["latest"]["free_low"] == 30
        assert c.post("/occupancy/from-frame", files={"image": ("f.jpg", b"", "image/jpeg")},
                      data={"zone_config": "{}"}).status_code == 400
