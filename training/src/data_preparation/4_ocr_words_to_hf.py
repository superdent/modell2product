import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC_DIR), str(PROJECT_DIR / "shared" / "src")]

from configuration import load_spec, unified_file
from log_setup import setup_logging
from normalization import (MONTH_NUMBERS, normalize_iban, normalize_identifier, parse_amount, parse_annotated_amount,
                           parse_dates, parse_percent)

DEFAULT_DATA_DIR = SRC_DIR.parent / "data"
MAX_SEQUENCE = 4
MAX_SEQUENCE_BY_TYPE = {"iban": 9}
MIN_IDENTIFIER_LENGTH = 3


def has_digit(word: str) -> bool:
    return any(character.isdigit() for character in word)


def value_matcher(field_type: str, text: str):
    if field_type == "amount":
        expected = parse_annotated_amount(text)
        if expected is None:
            return None

        def matches(words: list[str]) -> bool:
            if not (has_digit(words[0]) and has_digit(words[-1])):
                return False
            value = parse_amount("".join(words))
            return value is not None and abs(value) == abs(expected)
        return matches

    if field_type == "date":
        expected = parse_dates(text)
        if not expected:
            return None

        def matches(words: list[str]) -> bool:
            if not (has_digit(words[0]) or words[0].strip(".,").casefold() in MONTH_NUMBERS):
                return False
            return not expected.isdisjoint(parse_dates(" ".join(words)))
        return matches

    if field_type == "percentages":
        expected = parse_percent(text)
        if expected is None:
            return None

        def matches(words: list[str]) -> bool:
            joined = "".join(words)
            return has_digit(words[0]) and joined.endswith("%") and parse_percent(joined) == expected
        return matches

    if field_type == "iban":
        expected = normalize_iban(text)
        if len(expected) < MIN_IDENTIFIER_LENGTH:
            return None

        def matches(words: list[str]) -> bool:
            first = normalize_iban(words[0])
            if not first or not expected.startswith(first):
                return False
            return normalize_iban("".join(words)) == expected
        return matches

    if field_type == "identifier":
        expected = normalize_identifier(text)
        if len(expected) < MIN_IDENTIFIER_LENGTH:
            return None

        def matches(words: list[str]) -> bool:
            if not expected.startswith(normalize_identifier(words[0])):
                return False
            return normalize_identifier("".join(words)) == expected
        return matches

    raise ValueError(f"Unbekannter Feldtyp: {field_type}")


def find_by_value(words: list[str], pages: list[int], matches, max_sequence: int = MAX_SEQUENCE) -> list[list[int]]:
    found = []
    start = 0
    while start < len(words):
        for length in range(1, max_sequence + 1):
            end = start + length
            if end > len(words) or pages[end - 1] != pages[start]:
                break
            if matches(words[start:end]):
                found.append(list(range(start, end)))
                start = end - 1
                break
        start += 1
    return found


def find_by_position(bboxes: list[list[int]], pages: list[int], page: int, bbox: list[float]) -> list[list[int]]:
    left, top, right, bottom = (1000 * value for value in bbox)
    inside = [
        index for index, (x0, y0, x1, y1) in enumerate(bboxes)
        if pages[index] == page and left <= (x0 + x1) / 2 <= right and top <= (y0 + y1) / 2 <= bottom
    ]
    return [inside] if inside else []


def label_record(record: dict, ocr: dict, fields: list[dict], log) -> set[str]:
    words, bboxes, pages, confidences = [], [], [], []
    for page in ocr["pages"]:
        words += page["words"]
        bboxes += page["bboxes"]
        confidences += page["confidences"]
        pages += [page["page"]] * len(page["words"])

    tags = ["O"] * len(words)
    found = set()
    for field in fields:
        name = field["name"]
        for entry in record["fields"].get(name, []):
            if entry.get("bbox") is not None and entry.get("page") is not None:
                sequences = find_by_position(bboxes, pages, entry["page"], entry["bbox"])
            else:
                matches = value_matcher(field["type"], entry["text"])
                max_sequence = MAX_SEQUENCE_BY_TYPE.get(field["type"], MAX_SEQUENCE)
                sequences = find_by_value(words, pages, matches, max_sequence) if matches else []
            sequences = [sequence for sequence in sequences if all(tags[index] == "O" for index in sequence)]
            for sequence in sequences:
                for position, index in enumerate(sequence):
                    tags[index] = f"{'B' if position == 0 else 'I'}-{name}"
            if sequences:
                found.add(name)
            else:
                log.debug(f"{record['id']}: {name} '{entry['text']}' nicht gefunden")

    record.update(words=words, bboxes=bboxes, ner_tags=tags, word_pages=pages, confidences=confidences)
    return found


def read_ocr(path: Path) -> dict[str, dict]:
    results = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            result = json.loads(line)
            results[result["id"]] = result
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    log = setup_logging(__file__)

    unified_dir = args.data_dir.resolve() / "unified"
    out_dir = (args.out_dir or unified_dir).resolve()
    inputs = sorted(unified_dir.glob("*/*/*_hf_partial.jsonl"))
    log.info(f"{len(inputs)} Eingabedateien")

    for input_path in inputs:
        document_type, source = input_path.parent.relative_to(unified_dir).parts
        ocr_path = unified_file(unified_dir, document_type, source, "ocr_words")
        if not ocr_path.exists():
            log.warning(f"{input_path.name}: {ocr_path.name} fehlt, übersprungen")
            continue
        log.info(f"{input_path.name} + {ocr_path.name}")

        fields = load_spec(document_type)["fields"]
        ocr_results = read_ocr(ocr_path)
        target = unified_file(out_dir, document_type, source, "hf")
        target.parent.mkdir(parents=True, exist_ok=True)

        annotated, found = Counter(), Counter()
        written = missing = 0
        with input_path.open(encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
            for line in reader:
                record = json.loads(line)
                ocr = ocr_results.get(record["id"])
                if ocr is None:
                    missing += 1
                    log.debug(f"{record['id']}: keine OCR-Daten")
                    continue
                annotated.update(name for name, values in record["fields"].items() if values)
                found.update(label_record(record, ocr, fields, log))
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

        log.info(f"{written} Dokumente, {missing} ohne OCR-Daten -> {target}")
        for field in fields:
            log.info(f"  {field['name']}: {found[field['name']]} von {annotated[field['name']]} gefunden")


if __name__ == "__main__":
    main()
