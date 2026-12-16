from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


class Facility(Base):
    __tablename__ = "facility"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    # pending | approved | rejected  (approval flow comes in a later step)
    status: Mapped[str] = mapped_column(String(16), default="approved")


class Zone(Base):
    __tablename__ = "zone"
    zone_id: Mapped[str] = mapped_column(String(64), primary_key=True)  # globally unique
    facility_id: Mapped[str] = mapped_column(ForeignKey("facility.id"), index=True)
    zone_type: Mapped[str] = mapped_column(String(16))  # managed | open
    capacity: Mapped[int] = mapped_column(Integer)
    price_per_hour: Mapped[float] = mapped_column(Float, default=0.0)


class OccupancyRow(Base):
    """One stored OccupancyUpdate (same fields as docs/api_contract.md)."""
    __tablename__ = "occupancy_update"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    facility_id: Mapped[str] = mapped_column(String(64))
    zone_id: Mapped[str] = mapped_column(String(64))
    ts: Mapped[datetime] = mapped_column(DateTime)  # naive UTC
    zone_type: Mapped[str] = mapped_column(String(16))
    capacity: Mapped[int] = mapped_column(Integer)
    free_low: Mapped[int] = mapped_column(Integer)
    free_high: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    age_seconds: Mapped[float] = mapped_column(Float)
    interval_level: Mapped[float] = mapped_column(Float, default=0.8)
    __table_args__ = (Index("ix_occ_zone_ts", "zone_id", "ts"),)


class CheckinRow(Base):
    __tablename__ = "checkin_event"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(String(64), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime)
    type: Mapped[str] = mapped_column(String(4))
    user_id: Mapped[str] = mapped_column(String(64))


class Booking(Base):
    """HELD -> CONFIRMED -> CHECKED_IN -> COMPLETED ; or CANCELLED / EXPIRED."""
    __tablename__ = "booking"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zone.zone_id"), index=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    state: Mapped[str] = mapped_column(String(16), default="HELD")
    start_ts: Mapped[datetime] = mapped_column(DateTime)  # naive UTC
    end_ts: Mapped[datetime] = mapped_column(DateTime)
    amount: Mapped[float] = mapped_column(Float, default=0.0)
    order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    payment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created: Mapped[datetime] = mapped_column(DateTime)


class ArrivalToken(Base):
    """Open zones only. NOT a guaranteed spot."""
    __tablename__ = "arrival_token"
    code: Mapped[str] = mapped_column(String(16), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zone.zone_id"), index=True)
    user_id: Mapped[str] = mapped_column(String(64))
    eta_ts: Mapped[datetime] = mapped_column(DateTime)
    expires: Mapped[datetime] = mapped_column(DateTime)
    state: Mapped[str] = mapped_column(String(12), default="ACTIVE")  # ACTIVE | USED | EXPIRED
