"""Reservations: managed-lot Booking (guaranteed, 10-min Redis hold, pay, QR) and open-zone Arrival Token."""
import io
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .db import get_db
from .kv import kv
from .models import ArrivalToken, Booking, CheckinRow, Facility, OccupancyRow, Zone

router = APIRouter(tags=["booking"])
ACTIVE = ("HELD", "CONFIRMED", "CHECKED_IN")


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _hold_key(bid: str) -> str:
    return f"hold:{bid}"


def _view(b: Booking) -> dict:
    return {"id": b.id, "zone_id": b.zone_id, "user_id": b.user_id, "state": b.state,
            "start": b.start_ts.isoformat() + "Z", "end": b.end_ts.isoformat() + "Z", "amount": b.amount,
            "order_id": b.order_id, "payment_id": b.payment_id,
            "qr_payload": f"PARK:{b.id}" if b.state in ("CONFIRMED", "CHECKED_IN", "COMPLETED") else None,
            "hold_seconds_left": kv.ttl(_hold_key(b.id)) if b.state == "HELD" else None}


def _approved_zone(db: Session, zone_id: str, lock: bool = False) -> Zone:
    """Zone of an APPROVED facility. lock=True takes a row lock (Postgres) so two requests cannot take the last slot."""
    q = select(Zone).where(Zone.zone_id == zone_id)
    z = db.scalars(q.with_for_update() if lock else q).first()
    if z is None:
        raise HTTPException(404, "Unknown zone")
    f = db.get(Facility, z.facility_id)
    if f is None or f.status != "approved":
        raise HTTPException(409, "Facility is not approved")
    return z


def get_booking(db: Session, bid: str) -> Booking:
    b = db.get(Booking, bid)
    if b is None:
        raise HTTPException(404, "Unknown booking")
    if b.state == "HELD" and kv.get(_hold_key(b.id)) is None:  # hold TTL ran out -> lazy expiry
        b.state = "EXPIRED"
        db.commit()
    return b


def free_slots(db: Session, z: Zone, start: datetime, end: datetime) -> int:
    """Latest fresh estimate's free_low (capacity if older than 30 min / none) minus overlapping bookings."""
    r = db.scalars(select(OccupancyRow).where(OccupancyRow.zone_id == z.zone_id)
                   .order_by(OccupancyRow.ts.desc(), OccupancyRow.id.desc()).limit(1)).first()
    base = r.free_low if r and (now() - r.ts) < timedelta(minutes=30) else z.capacity
    q = select(Booking).where(Booking.zone_id == z.zone_id, Booking.state.in_(ACTIVE),
                              Booking.start_ts < end, Booking.end_ts > start)
    n = 0
    for b in db.scalars(q):
        if b.state == "HELD" and kv.get(_hold_key(b.id)) is None:
            continue
        n += 1
    return max(0, base - n)


class BookReq(BaseModel):
    zone_id: str
    user_id: str
    duration_min: int = Field(60, ge=15, le=24 * 60)
    eta_min: int = Field(0, ge=0, le=120)  # minutes until arrival (the free-slot estimate is only valid for the next hours)


@router.post("/bookings", status_code=201)
def create_booking(req: BookReq, db: Session = Depends(get_db)):
    z = _approved_zone(db, req.zone_id, lock=True)
    if z.zone_type != "managed":
        raise HTTPException(400, "Open zones cannot be booked; use POST /arrival-tokens")
    start = now() + timedelta(minutes=req.eta_min)
    end = start + timedelta(minutes=req.duration_min)
    if free_slots(db, z, start, end) < 1:
        raise HTTPException(409, "No free slot for that time")
    b = Booking(id=uuid.uuid4().hex[:12], zone_id=z.zone_id, user_id=req.user_id, state="HELD",
                start_ts=start, end_ts=end, amount=round(z.price_per_hour * req.duration_min / 60, 2), created=now())
    db.add(b)
    db.commit()
    kv.set(_hold_key(b.id), "1", config.HOLD_SECONDS)
    v = _view(b)
    v["hold_seconds_left"] = config.HOLD_SECONDS
    return v


@router.get("/bookings/{bid}")
def read_booking(bid: str, db: Session = Depends(get_db)):
    return _view(get_booking(db, bid))


def mark_paid(db: Session, b: Booking, payment_id: str | None):
    """HELD -> CONFIRMED. Called by mock confirm, client verify and the Razorpay webhook (idempotent)."""
    if b.state == "CONFIRMED":
        return b
    if b.state != "HELD":
        raise HTTPException(409, f"Cannot confirm a {b.state} booking")
    b.state, b.payment_id = "CONFIRMED", payment_id
    kv.delete(_hold_key(b.id))
    db.commit()
    return b


def settle_paid(db: Session, b: Booking, payment_id: str | None) -> Booking:
    """Money was captured (client verify or webhook). HELD -> CONFIRMED. If the hold lapsed first, confirm only
    when a slot is still free, else REFUND_DUE (this code does not issue refunds: use the Razorpay dashboard)."""
    if b.state in ("CONFIRMED", "CHECKED_IN", "COMPLETED", "REFUND_DUE"):
        return b  # idempotent: webhook retries, verify + webhook both arriving
    if b.state == "HELD":
        return mark_paid(db, b, payment_id)
    if b.state == "EXPIRED" and free_slots(db, db.get(Zone, b.zone_id), b.start_ts, b.end_ts) >= 1:
        b.state, b.payment_id = "CONFIRMED", payment_id
    else:  # slot taken meanwhile, or the booking was cancelled before the payment landed
        b.state, b.payment_id = "REFUND_DUE", payment_id
    db.commit()
    return b


@router.post("/bookings/{bid}/confirm")
def confirm_mock(bid: str, db: Session = Depends(get_db)):
    """Mock payment for local dev. Disabled when Razorpay keys are configured."""
    if not config.MOCK_PAYMENTS:
        raise HTTPException(403, "Mock payment disabled; use POST /bookings/{id}/pay")
    return _view(mark_paid(db, get_booking(db, bid), "mock_" + secrets.token_hex(4)))


@router.post("/bookings/{bid}/cancel")
def cancel(bid: str, db: Session = Depends(get_db)):
    b = get_booking(db, bid)
    if b.state not in ("HELD", "CONFIRMED"):
        raise HTTPException(409, f"Cannot cancel a {b.state} booking")
    b.state = "CANCELLED"
    kv.delete(_hold_key(b.id))
    db.commit()
    return _view(b)


def _gate(db: Session, bid: str, frm: str, to: str, ev: str):
    b = get_booking(db, bid)
    if b.state != frm:
        raise HTTPException(409, f"Booking is {b.state}, expected {frm}")
    b.state = to
    db.add(CheckinRow(zone_id=b.zone_id, ts=now(), type=ev, user_id=b.user_id))  # feeds fusion
    db.commit()
    return _view(b)


@router.post("/bookings/{bid}/check-in")
def check_in(bid: str, db: Session = Depends(get_db)):
    return _gate(db, bid, "CONFIRMED", "CHECKED_IN", "in")


@router.post("/bookings/{bid}/check-out")
def check_out(bid: str, db: Session = Depends(get_db)):
    return _gate(db, bid, "CHECKED_IN", "COMPLETED", "out")


@router.get("/bookings/{bid}/qr.svg")
def qr_svg(bid: str, db: Session = Depends(get_db)):
    b = get_booking(db, bid)
    if b.state not in ("CONFIRMED", "CHECKED_IN", "COMPLETED"):
        raise HTTPException(409, "QR is available after payment")
    import segno
    buf = io.BytesIO()
    segno.make(f"PARK:{b.id}").save(buf, kind="svg", scale=6)
    return Response(buf.getvalue(), media_type="image/svg+xml")


# ---- Open zones: Arrival Token (not guaranteed) ----
class TokenReq(BaseModel):
    zone_id: str
    user_id: str
    eta_min: int = Field(0, ge=0, le=24 * 60)


TOKEN_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # no 0/O/1/I


def _token_view(t: ArrivalToken) -> dict:
    return {"code": t.code, "zone_id": t.zone_id, "state": "ACTIVE", "expires": t.expires.isoformat() + "Z",
            "guaranteed": False, "note": "Not a guaranteed spot: open zones have no marked slots."}


@router.post("/arrival-tokens", status_code=201)
def create_token(req: TokenReq, db: Session = Depends(get_db)):
    z = _approved_zone(db, req.zone_id)
    if z.zone_type != "open":
        raise HTTPException(400, "Managed zones use POST /bookings")
    for t in db.scalars(select(ArrivalToken).where(ArrivalToken.zone_id == z.zone_id,
                                                   ArrivalToken.user_id == req.user_id,
                                                   ArrivalToken.state == "ACTIVE")):
        if kv.get(f"token:{t.code}") is not None:
            return _token_view(t)  # one live token per user and zone: return the same one
    code = next(c for c in ("TK-" + "".join(secrets.choice(TOKEN_ALPHABET) for _ in range(5)) for _ in range(20))
                if db.get(ArrivalToken, c) is None)
    t = ArrivalToken(code=code, zone_id=z.zone_id, user_id=req.user_id,
                     eta_ts=now() + timedelta(minutes=req.eta_min), expires=now() + timedelta(seconds=config.TOKEN_SECONDS))
    db.add(t)
    db.commit()
    kv.set(f"token:{t.code}", "1", config.TOKEN_SECONDS)
    return _token_view(t)


@router.get("/arrival-tokens/{code}")
def read_token(code: str, db: Session = Depends(get_db)):
    t = db.get(ArrivalToken, code)
    if t is None:
        raise HTTPException(404, "Unknown token")
    if t.state == "ACTIVE" and kv.get(f"token:{code}") is None:
        t.state = "EXPIRED"
        db.commit()
    return {"code": t.code, "zone_id": t.zone_id, "state": t.state, "expires": t.expires.isoformat() + "Z", "guaranteed": False}


@router.post("/arrival-tokens/{code}/use")
def use_token(code: str, db: Session = Depends(get_db)):
    t = db.get(ArrivalToken, code)
    if t is None:
        raise HTTPException(404, "Unknown token")
    if kv.get(f"token:{code}") is None or t.state != "ACTIVE":
        t.state = "EXPIRED" if t.state == "ACTIVE" else t.state
        db.commit()
        raise HTTPException(409, f"Token is {t.state}")
    t.state = "USED"
    kv.delete(f"token:{code}")
    db.add(CheckinRow(zone_id=t.zone_id, ts=now(), type="in", user_id=t.user_id))
    db.commit()
    return {"code": t.code, "state": t.state}
