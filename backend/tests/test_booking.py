import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from backend.app import config
from backend.app.kv import kv
from backend.app.main import app

ADMIN = {"X-Admin-Key": config.ADMIN_KEY}


def test_booking_flow_and_expiry():
    with TestClient(app) as c:
        b = c.post("/bookings", json={"zone_id": "ZONE-LEVEL-2", "user_id": "U1"})
        assert b.status_code == 201 and b.json()["state"] == "HELD" and b.json()["hold_seconds_left"] == 600
        bid = b.json()["id"]
        assert c.get(f"/bookings/{bid}/qr.svg").status_code == 409  # not paid yet
        assert c.post(f"/bookings/{bid}/confirm").json()["state"] == "CONFIRMED"
        assert c.get(f"/bookings/{bid}/qr.svg").headers["content-type"] == "image/svg+xml"
        assert c.post(f"/bookings/{bid}/check-in").json()["state"] == "CHECKED_IN"
        assert c.post(f"/bookings/{bid}/cancel").status_code == 409
        assert c.post(f"/bookings/{bid}/check-out").json()["state"] == "COMPLETED"
        # hold expiry (TTL gone) -> EXPIRED, cannot pay
        h = c.post("/bookings", json={"zone_id": "ZONE-LEVEL-2", "user_id": "U2"}).json()["id"]
        kv.delete(f"hold:{h}")
        assert c.get(f"/bookings/{h}").json()["state"] == "EXPIRED"
        assert c.post(f"/bookings/{h}/confirm").status_code == 409


def test_capacity_and_zone_types():
    with TestClient(app) as c:
        assert c.post("/bookings", json={"zone_id": "ZONE-STREET", "user_id": "U"}).status_code == 400
        assert c.post("/arrival-tokens", json={"zone_id": "ZONE-LEVEL-1", "user_id": "U"}).status_code == 400
        assert c.post("/bookings", json={"zone_id": "NOPE", "user_id": "U"}).status_code == 404


def test_sold_out():
    from datetime import datetime, timezone
    with TestClient(app) as c:
        ts = datetime.now(timezone.utc).isoformat()
        c.post("/occupancy", json=dict(facility_id="FAC-CENTRAL", zone_id="ZONE-LEVEL-1", timestamp=ts, zone_type="managed",
                                       capacity=50, free_low=1, free_high=1, source="manual", confidence=0.9,
                                       age_seconds=0, interval_level=0.8))
        assert c.post("/bookings", json={"zone_id": "ZONE-LEVEL-1", "user_id": "A"}).status_code == 201
        assert c.post("/bookings", json={"zone_id": "ZONE-LEVEL-1", "user_id": "B"}).status_code == 409


def test_arrival_token():
    with TestClient(app) as c:
        zid = next(z["zone_id"] for z in c.get("/zones").json() if z["zone_type"] == "open")
        t = c.post("/arrival-tokens", json={"zone_id": zid, "user_id": "U1"}).json()
        assert t["code"].startswith("TK-") and t["guaranteed"] is False
        assert c.post(f"/arrival-tokens/{t['code']}/use").json()["state"] == "USED"
        assert c.post(f"/arrival-tokens/{t['code']}/use").status_code == 409
        t2 = c.post("/arrival-tokens", json={"zone_id": zid, "user_id": "U1"}).json()["code"]
        kv.delete(f"token:{t2}")
        assert c.get(f"/arrival-tokens/{t2}").json()["state"] == "EXPIRED"


def test_facility_approval():
    with TestClient(app) as c:
        f = {"id": "FAC-NEW", "name": "New Lot", "lat": 18.5, "lon": 73.8,
             "zones": [{"zone_id": "ZONE-NEW-1", "zone_type": "managed", "capacity": 20, "price_per_hour": 20}]}
        assert c.post("/facilities", json=f).json()["status"] == "pending"
        assert c.post("/facilities", json=f).status_code == 409
        assert "ZONE-NEW-1" not in [z["zone_id"] for z in c.get("/zones").json()]  # hidden while pending
        assert c.post("/admin/facilities/FAC-NEW/approve").status_code == 401
        assert [x["id"] for x in c.get("/admin/facilities?status=pending", headers=ADMIN).json()] == ["FAC-NEW"]
        assert c.post("/admin/facilities/FAC-NEW/approve", headers=ADMIN).json()["status"] == "approved"
        assert "ZONE-NEW-1" in [z["zone_id"] for z in c.get("/zones").json()]
        assert any(z["zone_id"] == "ZONE-NEW-1" and z["online"] is False for z in c.get("/admin/zones/status", headers=ADMIN).json())
        f2 = dict(f, id="FAC-BAD", zones=[dict(f["zones"][0], zone_id="ZONE-BAD-1")])
        c.post("/facilities", json=f2)
        assert c.post("/admin/facilities/FAC-BAD/reject", headers=ADMIN).json()["status"] == "rejected"


def test_razorpay_webhook_and_verify(monkeypatch):
    monkeypatch.setattr(config, "RAZORPAY_WEBHOOK_SECRET", "whsec")
    monkeypatch.setattr(config, "RAZORPAY_KEY_SECRET", "ksec")
    with TestClient(app) as c:
        bid = c.post("/bookings", json={"zone_id": "ZONE-LEVEL-2", "user_id": "P"}).json()["id"]
        order = c.post(f"/bookings/{bid}/pay").json()
        assert order["mode"] == "mock" and order["order_id"] == f"order_mock_{bid}"
        body = json.dumps({"event": "payment.captured", "payload": {"payment": {"entity": {"id": "pay_1", "order_id": order["order_id"]}}}}).encode()
        h = {"X-Razorpay-Signature": hmac.new(b"whsec", body, hashlib.sha256).hexdigest()}
        assert c.post("/payments/razorpay/webhook", content=body, headers={"X-Razorpay-Signature": "bad"}).status_code == 400
        assert c.post("/payments/razorpay/webhook", content=body, headers=h).status_code == 200
        assert c.get(f"/bookings/{bid}").json()["state"] == "CONFIRMED"
        # client-side verify path
        b2 = c.post("/bookings", json={"zone_id": "ZONE-LEVEL-2", "user_id": "P"}).json()["id"]
        oid = c.post(f"/bookings/{b2}/pay").json()["order_id"]
        sig = hmac.new(b"ksec", f"{oid}|pay_2".encode(), hashlib.sha256).hexdigest()
        r = c.post("/payments/verify", json={"razorpay_order_id": oid, "razorpay_payment_id": "pay_2", "razorpay_signature": sig})
        assert r.json()["state"] == "CONFIRMED"
        assert c.post("/payments/verify", json={"razorpay_order_id": oid, "razorpay_payment_id": "pay_2", "razorpay_signature": "x"}).status_code == 400
