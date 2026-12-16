import os

# Default is a local SQLite file so you can run without Docker; Compose sets Postgres.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./parking_dev.db")
REDIS_URL = os.getenv("REDIS_URL", "")  # used from step 3 (slot holds, tokens)
SEED_DEMO = os.getenv("SEED_DEMO", "1") == "1"
VISION_URL = os.getenv("VISION_URL", "")  # e.g. http://vision:8000 ; empty = run vision in-process if installed
ADMIN_KEY = os.getenv("ADMIN_KEY", "admin")  # header X-Admin-Key for /admin/* (demo-level auth)
HOLD_SECONDS = int(os.getenv("HOLD_SECONDS", "600"))  # 10-minute slot hold
TOKEN_SECONDS = int(os.getenv("TOKEN_SECONDS", "1800"))  # Arrival Token validity
# Razorpay TEST mode. Keys empty -> mock payments (POST /bookings/{id}/confirm works).
RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "")
RAZORPAY_WEBHOOK_SECRET = os.getenv("RAZORPAY_WEBHOOK_SECRET", "")
MOCK_PAYMENTS = not RAZORPAY_KEY_ID
