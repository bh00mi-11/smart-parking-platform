from sqlalchemy.orm import Session

from backend.simulator.zones import ZONES

from .models import Facility, Zone

# Camera demo lots = the PKLot frames in vision/demo_assets (ids/capacity must match those configs).
# Locations are placeholders near Pune.
CAMERA_DEMO = [
    ("FAC-PUCPR", "Camera Demo Lot PUCPR", "ZONE-PUCPR", 100, 18.5400, 73.8300),
    ("FAC-UFPR04", "Camera Demo Lot UFPR04", "ZONE-UFPR04", 28, 18.5450, 73.8350),
    ("FAC-UFPR05", "Camera Demo Lot UFPR05", "ZONE-UFPR05", 40, 18.5500, 73.8400),
]


def seed_demo(db: Session):
    for z in ZONES:
        if db.get(Facility, z.facility_id) is None:
            db.add(Facility(id=z.facility_id, name=z.facility_name, lat=z.lat, lon=z.lon, status="approved"))
        if db.get(Zone, z.zone_id) is None:
            db.add(Zone(zone_id=z.zone_id, facility_id=z.facility_id, zone_type=z.zone_type,
                        capacity=z.capacity, price_per_hour=z.price_per_hour))
    for fid, name, zid, cap, lat, lon in CAMERA_DEMO:
        if db.get(Facility, fid) is None:
            db.add(Facility(id=fid, name=name, lat=lat, lon=lon, status="approved"))
        if db.get(Zone, zid) is None:
            db.add(Zone(zone_id=zid, facility_id=fid, zone_type="managed", capacity=cap, price_per_hour=30))
    db.commit()
