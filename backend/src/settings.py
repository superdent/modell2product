import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
SHARED_DIR = Path(os.environ.get("SHARED_DIR", PROJECT_DIR / "shared"))
TESSDATA_DIR = SHARED_DIR / "tessdata"
ORIENTATION_TESSDATA_DIR = BACKEND_DIR / "tessdata"
OCR_LANGUAGES = os.environ.get("OCR_LANGUAGES", "deu+eng+fra")
DATE_ORDER = os.environ.get("DATE_ORDER", "MDY")
MAX_FILE_BYTES = int(os.environ.get("MAX_FILE_BYTES", str(20 * 1024 * 1024)))
DPI = 300

sys.path.insert(0, str(SHARED_DIR / "src"))
