import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC_DIR), str(PROJECT_DIR / "shared" / "src")]

from configuration import load_source_config, load_spec, unified_file
from log_setup import setup_logging
from normalization import parse_percent

SOURCE = "zugferd"

DEFAULT_DATA_DIR = SRC_DIR.parent / "data"


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def resolve_all(root: ET.Element, path: str) -> list[str]:
    steps = [set(step.split("|")) for step in path.split("/")]
    values = []
    for element in root.iter():
        if local(element.tag) not in steps[0]:
            continue
        current = element
        for names in steps[1:]:
            current = next((item for item in current if local(item.tag) in names), None)
            if current is None:
                break
        if current is not None and current.text and current.text.strip():
            values.append(current.text.strip())
    return values


def resolve(root: ET.Element, path: str) -> str | None:
    return next(iter(resolve_all(root, path)), None)


def distinct_percentages(texts: list[str]) -> list[str]:
    values = {}
    for text in texts:
        value = parse_percent(text)
        if value is not None:
            values.setdefault(value, text)
    return [values[value] for value in sorted(values)]


def extract_xml(pdf_path: Path) -> bytes | None:
    reader = PdfReader(pdf_path)
    for name, contents in reader.attachments.items():
        if name.lower().endswith(".xml") and contents:
            return contents[0]
    return None


def convert_document(pdf_path: Path, corpus_dir: Path, data_dir: Path,
                     config: dict, specs: dict) -> dict | None:
    xml_bytes = extract_xml(pdf_path)
    if xml_bytes is None:
        return None
    root = ET.fromstring(xml_bytes)

    type_config = config["document_type"]
    type_code = resolve(root, type_config["path"])
    document_type = type_config["codes"].get(type_code, type_config["default"])

    spec = specs[document_type]
    fields = {}
    for field in spec["fields"]:
        path = config["fields"].get(field["name"])
        if path is None:
            texts = []
        elif field["type"] == "percentages":
            texts = distinct_percentages(resolve_all(root, path))
        else:
            texts = resolve_all(root, path)[:1]
        fields[field["name"]] = [{"text": text, "page": None, "bbox": None} for text in texts]

    relative = pdf_path.relative_to(corpus_dir)
    parts = relative.parts
    if "correct" in parts:
        layout = parts[parts.index("correct") + 1]
    else:
        layout = "-".join(parts[:-1])
    slug = re.sub(r"[^a-z0-9]+", "-", relative.with_suffix("").as_posix().lower()).strip("-")

    return {
        "id": f"{SOURCE}-{slug}",
        "source": SOURCE,
        "file": pdf_path.relative_to(data_dir).as_posix(),
        "document_type": document_type,
        "source_document_type": type_code,
        "spec_version": spec["version"],
        "layout_id": f"{SOURCE}-{layout.lower()}",
        "language": None,
        "words": [],
        "bboxes": [],
        "ner_tags": [],
        "fields": fields,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    log = setup_logging(__file__)

    config = load_source_config(SOURCE)
    type_config = config["document_type"]
    document_types = set(type_config["codes"].values()) | {type_config["default"]}
    specs = {document_type: load_spec(document_type) for document_type in document_types}
    for document_type, spec in sorted(specs.items()):
        for field in spec["fields"]:
            if field["name"] not in config["fields"]:
                log.warning(f"{document_type}: Feld {field['name']} hat keine Zuordnung in {SOURCE}.yaml")

    data_dir = args.data_dir.resolve()
    corpus_dir = data_dir / config["input_dir"]
    out_dir = (args.out_dir or data_dir / "unified").resolve()
    skip_folders = set(config.get("skip_folders", []))

    records: dict[str, list[dict]] = {}
    skipped = Counter()
    pdfs = sorted(p for p in corpus_dir.rglob("*") if p.suffix.lower() == ".pdf")
    for pdf_path in pdfs:
        relative = pdf_path.relative_to(corpus_dir)
        folder = next((part for part in relative.parts[:-1] if part in skip_folders), None)
        if folder is not None:
            skipped[folder] += 1
            log.debug(f"übersprungen: {relative.as_posix()} ({folder})")
            continue
        try:
            record = convert_document(pdf_path, corpus_dir, data_dir, config, specs)
        except Exception as error:
            skipped[type(error).__name__] += 1
            log.warning(f"Fehler: {relative.as_posix()} ({type(error).__name__}: {error})")
            continue
        if record is None:
            skipped["ohne XML"] += 1
            log.debug(f"übersprungen: {relative.as_posix()} (ohne XML)")
            continue
        records.setdefault(record["document_type"], []).append(record)

    for document_type, items in sorted(records.items()):
        target = unified_file(out_dir, document_type, SOURCE, "hf_partial")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        filled = Counter(name for item in items for name, values in item["fields"].items() if values)
        log.info(f"{document_type}: {len(items)} -> {target}")
        for field in specs[document_type]["fields"]:
            log.info(f"  {field['name']}: {filled[field['name']]}")
    log.info(f"übersprungen: {dict(skipped)}")


if __name__ == "__main__":
    main()
