import math
from datetime import timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.orm import Session
from vision.src.schemas import CheckInEvent, OccupancyUpdate

from .db import get_db
from .models import CheckinRow, Facility, OccupancyRow, Zone
from .vision_bridge import frame_to_update
from .ws import manager

router = APIRouter()


def _naive(dt):
    return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt


def _to_update(r: OccupancyRow) -> dict:
    return OccupancyUpdate(
        facility_id=r.facility_id, zone_id=r.zone_id, timestamp=r.ts.replace(tzinfo=timezone.utc),
        zone_type=r.zone_type, capacity=r.capacity, free_low=r.free_low, free_high=r.free_high,
        source=r.source, confidence=r.confidence, age_seconds=r.age_seconds,
        interval_level=r.interval_level).model_dump(mode="json")


def _store(db: Session, u: OccupancyUpdate):
    z = db.get(Zone, u.zone_id)
    if z is None or z.facility_id != u.facility_id:
        raise HTTPException(404, f"Unknown zone {u.facility_id}/{u.zone_id} (register it first)")
    if z.capacity != u.capacity or z.zone_type != u.zone_type:
        raise HTTPException(409, f"capacity/zone_type do not match registered zone {u.zone_id}")
    db.add(OccupancyRow(facility_id=u.facility_id, zone_id=u.zone_id, ts=_naive(u.timestamp),
                        zone_type=u.zone_type, capacity=u.capacity, free_low=u.free_low,
                        free_high=u.free_high, source=u.source, confidence=u.confidence,
                        age_seconds=u.age_seconds, interval_level=u.interval_level))


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/occupancy", status_code=201)
async def post_occupancy(u: OccupancyUpdate, db: Session = Depends(get_db)):
    _store(db, u)
    db.commit()
    payload = u.model_dump(mode="json")
    await manager.broadcast(payload)
    return payload


@router.post("/occupancy/batch", status_code=201)
async def post_occupancy_batch(items: list[OccupancyUpdate], broadcast: bool = True,
                               db: Session = Depends(get_db)):
    if len(items) > 5000:
        raise HTTPException(413, "max 5000 per batch")
    for u in items:
        _store(db, u)
    db.commit()
    if broadcast:
        for u in items:
            await manager.broadcast(u.model_dump(mode="json"))
    return {"stored": len(items)}


@router.post("/occupancy/from-frame", status_code=201)
async def occupancy_from_frame(image: UploadFile = File(...), zone_config: str = Form(...),
                               db: Session = Depends(get_db)):
    """Camera frame + zone_config JSON (see vision/demo_assets/*.json) -> vision -> stored + pushed OccupancyUpdate."""
    data = await image.read()
    if not data:
        raise HTTPException(400, "Uploaded image is empty")
    u = await frame_to_update(data, image.filename, zone_config)
    _store(db, u)
    db.commit()
    payload = u.model_dump(mode="json")
    await manager.broadcast(payload)
    return payload


@router.post("/checkins", status_code=201)
def post_checkin(e: CheckInEvent, db: Session = Depends(get_db)):
    if db.get(Zone, e.zone_id) is None:
        raise HTTPException(404, f"Unknown zone {e.zone_id}")
    db.add(CheckinRow(zone_id=e.zone_id, ts=_naive(e.timestamp), type=e.type, user_id=e.user_id))
    db.commit()
    return e.model_dump(mode="json")


@router.post("/checkins/batch", status_code=201)
def post_checkin_batch(items: list[CheckInEvent], db: Session = Depends(get_db)):
    if len(items) > 5000:
        raise HTTPException(413, "max 5000 per batch")
    known = set(db.scalars(select(Zone.zone_id)))
    rows = [CheckinRow(zone_id=e.zone_id, ts=_naive(e.timestamp), type=e.type, user_id=e.user_id)
            for e in items if e.zone_id in known]
    db.add_all(rows)
    db.commit()
    return {"stored": len(rows), "skipped_unknown_zone": len(items) - len(rows)}


def _km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def _latest(db: Session, zone_id: str):
    return db.scalars(select(OccupancyRow).where(OccupancyRow.zone_id == zone_id)
                      .order_by(OccupancyRow.ts.desc(), OccupancyRow.id.desc()).limit(1)).first()


@router.get("/zones")
def list_zones(zone_type: str | None = None, lat: float | None = None, lon: float | None = None,
               radius_km: float | None = None, db: Session = Depends(get_db)):
    """Zones of APPROVED facilities with their latest OccupancyUpdate (null if none yet)."""
    out = []
    q = select(Zone, Facility).join(Facility, Facility.id == Zone.facility_id).where(Facility.status == "approved")
    for z, f in db.execute(q):
        if zone_type and z.zone_type != zone_type:
            continue
        d = _km(lat, lon, f.lat, f.lon) if lat is not None and lon is not None else None
        if radius_km is not None and d is not None and d > radius_km:
            continue
        r = _latest(db, z.zone_id)
        out.append({"facility_id": f.id, "facility_name": f.name, "zone_id": z.zone_id,
                    "zone_type": z.zone_type, "capacity": z.capacity, "price_per_hour": z.price_per_hour,
                    "lat": f.lat, "lon": f.lon, "distance_km": None if d is None else round(d, 2),
                    "latest": _to_update(r) if r else None})
    if lat is not None and lon is not None:
        out.sort(key=lambda x: x["distance_km"])
    return out


@router.get("/zones/{zone_id}/occupancy")
def zone_history(zone_id: str, limit: int = Query(200, le=5000), db: Session = Depends(get_db)):
    if db.get(Zone, zone_id) is None:
        raise HTTPException(404, "Unknown zone")
    rows = db.scalars(select(OccupancyRow).where(OccupancyRow.zone_id == zone_id)
                      .order_by(OccupancyRow.ts.desc(), OccupancyRow.id.desc()).limit(limit)).all()
    return [_to_update(r) for r in reversed(rows)]


@router.websocket("/ws/occupancy")
async def ws_occupancy(ws: WebSocket, zone_id: str | None = None):
    """Pushes each new OccupancyUpdate as JSON. Optional ?zone_id= filter."""
    await manager.connect(ws, zone_id)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.drop(ws)
