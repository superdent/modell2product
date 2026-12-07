import os
from pathlib import Path
from zoneinfo import ZoneInfo

BATCH_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", BATCH_DIR / "data"))
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:18000")
BACKEND_TIMEOUT_SECONDS = float(os.environ.get("BACKEND_TIMEOUT_SECONDS", "300"))
DAILY_RUN_TIME = os.environ.get("DAILY_RUN_TIME", "02:00")
TIME_ZONE = ZoneInfo(os.environ.get("TIME_ZONE", "Europe/Berlin"))
DOCUMENT_TYPES = {"invoice": "Rechnung", "credit_note": "Gutschrift", "order": "Bestellung"}
SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}
