"""DocILE-Annotationen in unvollständige Hugging-Face-Datensätze umwandeln."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC_DIR), str(PROJECT_DIR / "shared" / "src")]

from configuration import load_source_config, load_spec, unified_file
from log_setup import setup_logging

SOURCE = "docile"

DEFAULT_DATA_DIR = SRC_DIR.parent / "data"


def convert_document(annotation: dict, doc_id: str, pdf_path: Path, data_dir: Path,
                     config: dict, specs: dict) -> dict | None:
    metadata = annotation["metadata"]
    source_type = metadata.get("document_type")
    document_type = config["document_types"].get(source_type)
    if document_type is None:
        return None

    spec = specs[document_type]
    names = [field["name"] for field in spec["fields"]]
    fields = {name: [] for name in names}
    for extraction in annotation["field_extractions"]:
        for name in names:
            if config["fields"].get(name) == extraction["fieldtype"]:
                fields[name].append(
                    {
                        "text": extraction["text"],
                        "page": extraction["page"],
                        "bbox": extraction["bbox"],
                    }
                )

    return {
        "id": f"{SOURCE}-{doc_id}",
        "source": SOURCE,
        "file": pdf_path.relative_to(data_dir).as_posix(),
        "document_type": document_type,
        "source_document_type": source_type,
        "spec_version": spec["version"],
        "layout_id": f"{SOURCE}-{metadata.get('cluster_id')}",
        "language": metadata.get("language"),
        "words": [],
        "bboxes": [],
        "ner_tags": [],
        "fields": fields,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    log = setup_logging(__file__)

    config = load_source_config(SOURCE)
    specs = {document_type: load_spec(document_type)
             for document_type in set(config["document_types"].values())}
    for document_type, spec in sorted(specs.items()):
        for field in spec["fields"]:
            if field["name"] not in config["fields"]:
                log.warning(f"{document_type}: Feld {field['name']} hat keine Zuordnung in {SOURCE}.yaml")

    data_dir = args.data_dir.resolve()
    input_dir = data_dir / config["input_dir"]
    out_dir = (args.out_dir or data_dir / "unified").resolve()

    records: dict[str, list[dict]] = {}
    skipped = Counter()
    for annotation_path in sorted((input_dir / "annotations").glob("*.json")):
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        doc_id = annotation_path.stem
        pdf_path = input_dir / "pdfs" / f"{doc_id}.pdf"
        record = convert_document(annotation, doc_id, pdf_path, data_dir, config, specs)
        if record is None:
            source_type = annotation["metadata"].get("document_type")
            skipped[source_type] += 1
            log.debug(f"übersprungen: {annotation_path.name} ({source_type})")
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
