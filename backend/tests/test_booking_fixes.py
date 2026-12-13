import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from backend.app import config
from backend.app.kv import kv
from backend.app.main import app

ADMIN = {"X-Admin-Key": config.ADMIN_KEY}


def facility(c, fid, ztype="managed", cap=1, approve=True):
    r = c.post("/facilities", json={"id": fid, "name": fid, "lat": 18.5, "lon": 73.8,
                                    "zones": [{"zone_id": "Z-" + fid, "zone_type": ztype, "capacity": cap,
                                               "price_per_hour": 20}]})
    assert r.status_code == 201
    if approve:
        assert c.post(f"/admin/facilities/{fid}/approve", headers=ADMIN).status_code == 200
    return "Z-" + fid


def expire_hold(bid):
    kv.delete(f"hold:{bid}")


def pay_event(order_id, pay_id="pay_x"):
    return json.dumps({"event": "payment.captured",
                       "payload": {"payment": {"entity": {"id": pay_id, "order_id": order_id}}}}).encode()


def hook(c, body):
    sig = hmac.new(b"whsec", body, hashlib.sha256).hexdigest()
    return c.post("/payments/razorpay/webhook", content=body, headers={"X-Razorpay-Signature": sig})


def held_with_order(c, zone, user):
    b = c.post("/bookings", json={"zone_id": zone, "user_id": user}).json()
    oid = c.post(f"/bookings/{b['id']}/pay").json()["order_id"]
    return b["id"], oid


def test_unapproved_facility_cannot_be_booked():
    with TestClient(app) as c:
        zm = facility(c, "PEND-M", approve=False)
        zo = facility(c, "PEND-O", ztype="open", approve=False)
        assert c.post("/bookings", json={"zone_id": zm, "user_id": "u"}).status_code == 409
        assert c.post("/arrival-tokens", json={"zone_id": zo, "user_id": "u"}).status_code == 409
        c.post("/admin/facilities/PEND-M/approve", headers=ADMIN)
        assert c.post("/bookings", json={"zone_id": zm, "user_id": "u"}).status_code == 201


def test_paid_after_expiry_confirms_when_slot_still_free(monkeypatch):
    monkeypatch.setattr(config, "RAZORPAY_WEBHOOK_SECRET", "whsec")
    with TestClient(app) as c:
        z = facility(c, "LATE-OK")
        bid, oid = held_with_order(c, z, "u1")
        expire_hold(bid)
        assert hook(c, pay_event(oid)).status_code == 200
        assert c.get(f"/bookings/{bid}").json()["state"] == "CONFIRMED"
        assert hook(c, pay_event(oid)).status_code == 200  # webhook retry is harmless
        assert c.get(f"/bookings/{bid}").json()["state"] == "CONFIRMED"


def test_paid_after_expiry_with_slot_taken_is_refund_due(monkeypatch):
    monkeypatch.setattr(config, "RAZORPAY_WEBHOOK_SECRET", "whsec")
    with TestClient(app) as c:
        z = facility(c, "LATE-FULL")  # capacity 1
        a, oid = held_with_order(c, z, "u1")
        expire_hold(a)
        other = c.post("/bookings", json={"zone_id": z, "user_id": "u2"})
        assert other.status_code == 201  # the only slot went to someone else
        assert hook(c, pay_event(oid)).status_code == 200
        assert c.get(f"/bookings/{a}").json()["state"] == "REFUND_DUE"
        assert c.get(f"/bookings/{other.json()['id']}").json()["state"] == "HELD"  # not displaced


def test_client_verify_after_expiry_matches_webhook(monkeypatch):
    monkeypatch.setattr(config, "RAZORPAY_KEY_SECRET", "ksec")
    with TestClient(app) as c:
        z = facility(c, "LATE-VERIFY")
        bid, oid = held_with_order(c, z, "u1")
        expire_hold(bid)
        sig = hmac.new(b"ksec", f"{oid}|pay_9".encode(), hashlib.sha256).hexdigest()
        r = c.post("/payments/verify", json={"razorpay_order_id": oid, "razorpay_payment_id": "pay_9",
                                             "razorpay_signature": sig})
        assert r.status_code == 200 and r.json()["state"] == "CONFIRMED"


def test_last_slot_is_not_oversold():
    with TestClient(app) as c:
        z = facility(c, "ONE-SLOT")
        assert c.post("/bookings", json={"zone_id": z, "user_id": "a"}).status_code == 201
        assert c.post("/bookings", json={"zone_id": z, "user_id": "b"}).status_code == 409


def test_hold_countdown_and_eta_limit():
    with TestClient(app) as c:
        z = facility(c, "COUNTDOWN", cap=5)
        b = c.post("/bookings", json={"zone_id": z, "user_id": "u"}).json()
        left = c.get(f"/bookings/{b['id']}").json()["hold_seconds_left"]
        assert 0 < left <= config.HOLD_SECONDS
        assert c.post("/bookings", json={"zone_id": z, "user_id": "u", "eta_min": 600}).status_code == 422


def test_token_is_idempotent_per_user():
    with TestClient(app) as c:
        z = facility(c, "TOK-OPEN", ztype="open", cap=10)
        a = c.post("/arrival-tokens", json={"zone_id": z, "user_id": "u"}).json()
        b = c.post("/arrival-tokens", json={"zone_id": z, "user_id": "u"}).json()
        other = c.post("/arrival-tokens", json={"zone_id": z, "user_id": "v"}).json()
        assert a["code"] == b["code"] != other["code"] and a["guaranteed"] is False
