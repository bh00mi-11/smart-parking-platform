from dataclasses import dataclass


@dataclass(frozen=True)
class ZoneSpec:
    facility_id: str
    facility_name: str
    zone_id: str  # globally unique (CheckInEvent only carries zone_id)
    zone_type: str  # "managed" | "open"
    capacity: int
    lat: float
    lon: float
    price_per_hour: float
    profile: str  # "commuter" | "leisure" | "event"
    anchor_min: int  # minutes between real observations
    noise_lot: str | None = None  # key in vision/outputs/camera_noise.json (managed only)
    event_weekdays: tuple = ()  # local weekday numbers, Mon=0
    event_hours: tuple = (18.0, 22.0)
    event_boost: float = 0.0


# Placeholder demo data around Pune. Names/coordinates are illustrative.
ZONES = [
    ZoneSpec("FAC-CENTRAL", "Central Plaza Lot", "ZONE-LEVEL-1", "managed", 50, 18.5314, 73.8446, 40, "commuter", 10, "UFPR04"),
    ZoneSpec("FAC-CENTRAL", "Central Plaza Lot", "ZONE-LEVEL-2", "managed", 40, 18.5314, 73.8446, 40, "commuter", 10, "UFPR05"),
    ZoneSpec("FAC-MALL", "Riverside Mall Roof", "ZONE-MALL-ROOF", "managed", 120, 18.5018, 73.8636, 30, "leisure", 10, "PUCPR"),
    ZoneSpec("FAC-NORTH", "North Surface Lot", "ZONE-OPEN-SURFACE", "open", 80, 18.5679, 73.9143, 20, "commuter", 30),
    ZoneSpec("FAC-STADIUM", "Stadium Event Zone", "ZONE-EVENT-OPEN", "open", 200, 18.6746, 73.8872, 50, "event", 30,
             None, (4, 5), (17.0, 22.0), 0.80),
    ZoneSpec("FAC-MARKET", "Market Street", "ZONE-STREET", "open", 60, 18.5196, 73.8553, 20, "leisure", 30,
             None, (6,), (8.0, 13.0), 0.30),
]
