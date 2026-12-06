# Build from the repo root:  docker compose -f backend/docker-compose.yml up --build
FROM python:3.12-slim
WORKDIR /srv
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend
# the shared contract (Member 1) is the single source of truth for the schemas
COPY vision/src/schemas.py vision/src/schemas.py
COPY vision/outputs/camera_noise.json vision/outputs/camera_noise.json
RUN touch vision/src/__init__.py
ENV PYTHONPATH=/srv
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
