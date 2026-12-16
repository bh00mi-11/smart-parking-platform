"""Facility registration (pending) + admin approval + zone online/offline status for the web console."""
from datetime import timedelta

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .booking import now
from .db import get_db
from .models import Facility, OccupancyRow, Zone

router = APIRouter(tags=["facilities"])
ONLINE_WITHIN = timedelta(minutes=10)


def admin_only(x_admin_key: str = Header(default="")):
    if x_admin_key != config.ADMIN_KEY:
        raise HTTPException(401, "Admin key required (header X-Admin-Key)")


class ZoneIn(BaseModel):
    zone_id: str
    zone_type: str = Field(pattern="^(managed|open)$")
    capacity: int = Field(gt=0)
    price_per_hour: float = 0.0


class FacilityIn(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    zones: list[ZoneIn] = Field(min_length=1)


@router.post("/facilities", status_code=201)
def register(f: FacilityIn, db: Session = Depends(get_db)):
    """Operator registers a facility. It stays 'pending' (hidden from /zones) until an admin approves it."""
    if db.get(Facility, f.id):
        raise HTTPException(409, "Facility id already exists")
    for z in f.zones:
        if db.get(Zone, z.zone_id):
            raise HTTPException(409, f"zone_id {z.zone_id} already exists (must be globally unique)")
    db.add(Facility(id=f.id, name=f.name, lat=f.lat, lon=f.lon, status="pending"))
    db.flush()
    for z in f.zones:
        db.add(Zone(zone_id=z.zone_id, facility_id=f.id, zone_type=z.zone_type, capacity=z.capacity,
                    price_per_hour=z.price_per_hour))
    db.commit()
    return {"id": f.id, "status": "pending"}


@router.get("/facilities/{fid}")
def facility_status(fid: str, db: Session = Depends(get_db)):
    f = db.get(Facility, fid)
    if f is None:
        raise HTTPException(404, "Unknown facility")
    return {"id": f.id, "name": f.name, "status": f.status}


@router.get("/admin/facilities", dependencies=[Depends(admin_only)])
def list_facilities(status: str | None = None, db: Session = Depends(get_db)):
    q = select(Facility)
    if status:
        q = q.where(Facility.status == status)
    return [{"id": f.id, "name": f.name, "lat": f.lat, "lon": f.lon, "status": f.status} for f in db.scalars(q)]


def _set(db: Session, fid: str, status: str):
    f = db.get(Facility, fid)
    if f is None:
        raise HTTPException(404, "Unknown facility")
    f.status = status
    db.commit()
    return {"id": f.id, "status": f.status}


@router.post("/admin/facilities/{fid}/approve", dependencies=[Depends(admin_only)])
def approve(fid: str, db: Session = Depends(get_db)):
    return _set(db, fid, "approved")


@router.post("/admin/facilities/{fid}/reject", dependencies=[Depends(admin_only)])
def reject(fid: str, db: Session = Depends(get_db)):
    return _set(db, fid, "rejected")


@router.get("/admin/zones/status", dependencies=[Depends(admin_only)])
def zone_status(db: Session = Depends(get_db)):
    """Last-updated time and online/offline (an update within 10 min) for every zone of approved facilities."""
    out = []
    for z, f in db.execute(select(Zone, Facility).join(Facility, Facility.id == Zone.facility_id)
                           .where(Facility.status == "approved")):
        r = db.scalars(select(OccupancyRow).where(OccupancyRow.zone_id == z.zone_id)
                       .order_by(OccupancyRow.ts.desc()).limit(1)).first()
        out.append({"zone_id": z.zone_id, "facility_id": f.id, "last_update": r.ts.isoformat() + "Z" if r else None,
                    "source": r.source if r else None, "online": bool(r and now() - r.ts < ONLINE_WITHIN)})
    return out
