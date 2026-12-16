"""Turns a camera frame into an OccupancyUpdate using Member 1's vision module.

Two modes:
- VISION_URL set  -> forward to the vision microservice (POST {VISION_URL}/vision/process-frame).
                     Recommended: keeps torch/opencv out of the backend image.
- VISION_URL empty -> call vision.src directly (needs vision/requirements.txt installed + model weights).
"""
import json

import httpx
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from vision.src.schemas import OccupancyUpdate

from . import config


async def frame_to_update(data: bytes, filename: str | None, zone_config: str) -> OccupancyUpdate:
    if config.VISION_URL:
        try:
            async with httpx.AsyncClient(timeout=60) as c:
                r = await c.post(f"{config.VISION_URL}/vision/process-frame",
                                 files={"image": (filename or "frame.jpg", data, "image/jpeg")},
                                 data={"zone_config": zone_config})
        except httpx.HTTPError as e:
            raise HTTPException(502, f"Vision service unreachable: {e}")
        if r.status_code != 200:
            raise HTTPException(502 if r.status_code >= 500 else r.status_code, f"Vision service: {r.text[:300]}")
        return OccupancyUpdate(**r.json())

    try:
        import cv2
        import numpy as np
        from vision.src.api import get_model
        from vision.src.camera_adapter import process_frame
    except ImportError as e:
        raise HTTPException(503, f"Vision not available ({e.name}). Set VISION_URL or install vision/requirements.txt")
    try:
        cfg = json.loads(zone_config)
    except ValueError as e:
        raise HTTPException(422, f"Invalid JSON in zone_config: {e}")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image")
    model = get_model()  # raises 503 if weights are missing
    try:
        return await run_in_threadpool(lambda: process_frame(
            cfg["facility_id"], cfg["zone_id"], img, cfg, classifier_model=model, device="cpu"))
    except (KeyError, ValueError) as e:
        raise HTTPException(422, f"Bad zone_config: {e}")
