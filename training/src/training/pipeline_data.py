import json
from pathlib import Path

import pandas as pd

from configuration import PROJECT_DIR

DATA_DIR = PROJECT_DIR / "training" / "data"
UNIFIED_DIR = DATA_DIR / "unified"
SPLIT_DIR = DATA_DIR / "split"
MODELS_DIR = PROJECT_DIR / "training" / "models"
REPORT_ROOT = PROJECT_DIR / "training" / "reports" / "candidate_ranking"
MODEL_FILE = "candidate_model.pkl"

MODEL_GROUPS = {"invoice": ["invoice", "credit_note"], "order": ["order"]}
TYPE_LABELS = {"invoice": "Rechnung", "order": "Bestellung", "credit_note": "Gutschrift"}
MODEL_LABELS = {"invoice": "Rechnung und Gutschrift", "order": "Bestellung"}
FIELD_LABELS = {
    "document_number": "Belegnummer",
    "date": "Datum",
    "total_amount": "Gesamtbetrag",
    "tax_amount": "Steuer",
    "customer_number": "Kundennummer",
    "net_amount": "Nettobetrag",
    "tax_rates": "Steuersätze",
    "iban": "IBAN",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_records(document_type: str) -> list[dict]:
    paths = sorted((UNIFIED_DIR / document_type).glob("*/*_hf.jsonl"))
    if not paths:
        raise FileNotFoundError(f"Keine aufbereiteten Daten für {document_type} unter {UNIFIED_DIR / document_type}")
    return [record for path in paths for record in read_jsonl(path)]


def split_file(document_type: str) -> Path:
    return SPLIT_DIR / f"{document_type}_split.csv"


def load_split(document_type: str) -> pd.DataFrame:
    path = split_file(document_type)
    if not path.exists():
        raise FileNotFoundError(f"Split fehlt: {path}, zuerst 1_split_documents.py ausführen")
    return pd.read_csv(path)


def version_numbers(paths) -> list[int]:
    return [int(path.name) for path in paths if path.is_dir() and path.name.isdigit()]


def next_version() -> str:
    existing = version_numbers([*MODELS_DIR.glob("*/*/*"), *REPORT_ROOT.glob("*")])
    return str(max(existing, default=0) + 1)


def model_dir(model_type: str, spec_version: str, version: str) -> Path:
    return MODELS_DIR / model_type / f"{model_type}-{spec_version}" / version


def latest_model_version() -> str:
    existing = version_numbers(path.parent for path in MODELS_DIR.glob(f"*/*/*/{MODEL_FILE}"))
    if not existing:
        raise FileNotFoundError(f"Kein Kandidatenmodell unter {MODELS_DIR}")
    return str(max(existing))
