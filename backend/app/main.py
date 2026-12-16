from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from . import config
from .db import Base, SessionLocal, engine
from .admin import router as admin_router
from .booking import router as booking_router
from .payments import router as payments_router
from .routes import router
from .seed import seed_demo


@asynccontextmanager
async def lifespan(app: FastAPI):
    if engine.dialect.name == "postgresql":
        with engine.begin() as c:  # PostGIS is installed in the db image; used for "zones near me" later
            c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(engine)
    if config.SEED_DEMO:
        with SessionLocal() as db:
            seed_demo(db)
    yield


app = FastAPI(title="Smart Parking Backend", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)
app.include_router(booking_router)
app.include_router(payments_router)
app.include_router(admin_router)
