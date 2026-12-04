# Backend (Member 3): FastAPI, database, simulator, Docker

Shapes come from `docs/api_contract.md` and `vision/src/schemas.py` (imported, not copied).

## Run (pick one; run commands from the repo root)
1. **No Docker:** `pip install -r backend/requirements.txt` then
   `uvicorn backend.app.main:app --reload`  (SQLite file, demo zones auto-seeded). Docs at http://localhost:8000/docs
2. **Docker:** `docker compose -f backend/docker-compose.yml up --build` (Postgres/PostGIS + Redis + API).
   Add live simulator: `... --profile sim up --build`

## Simulator
- Dataset: `python -m backend.simulator.cli generate --days 14` writes `backend/sim_out/` (git-ignored):
  `occupancy.jsonl` (contract OccupancyUpdate, source=simulator), `checkins.jsonl` (CheckInEvent),
  `truth.csv` (true occupied count, event flag, weekday, local hour: for forecasting and evaluation).
- Load into a running API: `python -m backend.simulator.cli load`
- Live stream (6 zones every 2 s): `python -m backend.simulator.cli live`
- Deterministic per `--seed`. Managed-zone camera error uses `vision/outputs/camera_noise.json`.
  Constants match `vision/src/fusion.py` (R 0.90/0.88, tau 600 s, z80 1.38, drift 3 slots^2/min).
  Rush hours follow IST. Events: stadium Fri/Sat 17-22h, market Sun 8-13h.

## API (step 1)
`GET /health` · `POST /occupancy` · `POST /occupancy/batch?broadcast=` · `POST /checkins` · `POST /checkins/batch`
`POST /occupancy/from-frame` (multipart: `image` + `zone_config` JSON as in `vision/demo_assets/*.json`) -> vision -> stored + pushed
`GET /zones?zone_type=&lat=&lon=&radius_km=` (approved facilities, latest estimate per zone)
`GET /zones/{zone_id}/occupancy?limit=` · `WS /ws/occupancy?zone_id=` (pushes each new OccupancyUpdate)

## Vision (camera frames)
Model weights are NOT in git: get `mobilenetv3_final.pth` from Bhoomi's Drive folder into `vision/outputs/`.
- Separate service (recommended): `uvicorn vision.src.main_vision:app --port 8001`, then run the backend with
  `VISION_URL=http://localhost:8001`. Docker: `--profile vision` (see docker-compose.yml).
- In-process (dev): `pip install -r vision/requirements.txt`, leave `VISION_URL` empty.
- Try it: `curl -F image=@vision/demo_assets/2012-09-12_06_05_16.jpg -F zone_config=<vision/demo_assets/2012-09-12_06_05_16.json localhost:8000/occupancy/from-frame`

## Test
`cd backend && pytest`

## Notes
- `zone_id` is globally unique because `CheckInEvent` carries only `zone_id`.
- POST /occupancy returns 404 for unknown zones and 409 if capacity/zone_type differ from the registered zone.
- "Zones near me" uses haversine for now; PostGIS queries come later.
