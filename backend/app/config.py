import os

# Default is a local SQLite file so you can run without Docker; Compose sets Postgres.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./parking_dev.db")
REDIS_URL = os.getenv("REDIS_URL", "")  # used from step 3 (slot holds, tokens)
SEED_DEMO = os.getenv("SEED_DEMO", "1") == "1"
VISION_URL = os.getenv("VISION_URL", "")  # e.g. http://vision:8000 ; empty = run vision in-process if installed
