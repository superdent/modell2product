from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_DIR / "training" / "config"
MODEL_SPECS_DIR = PROJECT_DIR / "training" / "model_specs"


def load_source_config(source: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{source}.yaml").read_text(encoding="utf-8"))


def load_spec(document_type: str) -> dict:
    return yaml.safe_load((MODEL_SPECS_DIR / document_type / "fields.yaml").read_text(encoding="utf-8"))


def field_names(document_type: str) -> list[str]:
    return [field["name"] for field in load_spec(document_type)["fields"]]


def unified_file(base_dir: Path, document_type: str, source: str, content: str) -> Path:
    return base_dir / document_type / source / f"{document_type}_{source}_{content}.jsonl"
