"""Razorpay TEST mode: create order -> client pays -> verify signature (client) and/or webhook (server)."""
import hashlib
import hmac
import json

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .booking import get_booking, mark_paid
from .db import get_db
from .models import Booking

router = APIRouter(tags=["payments"])


def _sig(secret: str, msg: bytes) -> str:
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


@router.post("/bookings/{bid}/pay")
async def create_order(bid: str, db: Session = Depends(get_db)):
    b = get_booking(db, bid)
    if b.state != "HELD":
        raise HTTPException(409, f"Booking is {b.state}; hold may have expired")
    if config.MOCK_PAYMENTS:
        b.order_id = f"order_mock_{b.id}"
        db.commit()
        return {"mode": "mock", "order_id": b.order_id, "amount": b.amount, "currency": "INR",
                "hint": f"POST /bookings/{b.id}/confirm to simulate payment"}
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post("https://api.razorpay.com/v1/orders", auth=(config.RAZORPAY_KEY_ID, config.RAZORPAY_KEY_SECRET),
                             json={"amount": int(round(b.amount * 100)), "currency": "INR", "receipt": b.id})
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Razorpay unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(502, f"Razorpay: {r.text[:200]}")
    b.order_id = r.json()["id"]
    db.commit()
    return {"mode": "razorpay_test", "order_id": b.order_id, "amount": b.amount, "currency": "INR", "key_id": config.RAZORPAY_KEY_ID}


class VerifyReq(BaseModel):
    razorpay_order_id: str
    razorpay_payment_id: str
    razorpay_signature: str


@router.post("/payments/verify")
def verify(req: VerifyReq, db: Session = Depends(get_db)):
    """Checkout success callback from the app: signature = HMAC_SHA256(order_id|payment_id, key_secret)."""
    if not config.RAZORPAY_KEY_SECRET:
        raise HTTPException(403, "Razorpay not configured")
    good = _sig(config.RAZORPAY_KEY_SECRET, f"{req.razorpay_order_id}|{req.razorpay_payment_id}".encode())
    if not hmac.compare_digest(good, req.razorpay_signature):
        raise HTTPException(400, "Bad signature")
    b = db.scalars(select(Booking).where(Booking.order_id == req.razorpay_order_id)).first()
    if b is None:
        raise HTTPException(404, "No booking for that order")
    mark_paid(db, get_booking(db, b.id), req.razorpay_payment_id)
    return {"booking_id": b.id, "state": "CONFIRMED"}


@router.post("/payments/razorpay/webhook")
async def webhook(request: Request, db: Session = Depends(get_db)):
    body = await request.body()
    if not config.RAZORPAY_WEBHOOK_SECRET:
        raise HTTPException(403, "Webhook secret not configured")
    sig = request.headers.get("X-Razorpay-Signature", "")
    if not hmac.compare_digest(_sig(config.RAZORPAY_WEBHOOK_SECRET, body), sig):
        raise HTTPException(400, "Bad signature")
    ev = json.loads(body)
    if ev.get("event") in ("payment.captured", "order.paid"):
        pay = ev.get("payload", {}).get("payment", {}).get("entity", {})
        b = db.scalars(select(Booking).where(Booking.order_id == pay.get("order_id"))).first()
        if b is not None and b.state in ("HELD", "EXPIRED"):
            # money was captured: confirm even if the hold lapsed meanwhile (slot permitting is a later refinement)
            b.state = "HELD"
            mark_paid(db, b, pay.get("id"))
    return {"ok": True}
