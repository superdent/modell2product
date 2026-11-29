"""PDF-Seiten rendern und mit Tesseract in Wörter mit Positionsrahmen umwandeln."""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pypdfium2 as pdfium

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC_DIR), str(PROJECT_DIR / "shared" / "src")]

from configuration import unified_file
from log_setup import setup_logging
from ocr import WordRecognizer

DEFAULT_DATA_DIR = SRC_DIR.parent / "data"
DEFAULT_TESSDATA_DIR = PROJECT_DIR / "shared" / "tessdata"

# DocILE gibt die Sprache an, bei ZUGFeRD ist sie unbekannt.
LANGUAGES = {"eng": "eng"}
DEFAULT_LANGUAGES = "deu+eng+fra"

_settings: dict = {}
_recognizers: dict[str, WordRecognizer] = {}


def init_worker(data_dir: Path, tessdata_dir: Path, dpi: int) -> None:
    _settings.update(data_dir=data_dir, tessdata_dir=tessdata_dir, dpi=dpi)


def recognizer(languages: str) -> WordRecognizer:
    if languages not in _recognizers:
        _recognizers[languages] = WordRecognizer(_settings["tessdata_dir"], languages)
    return _recognizers[languages]


def process(record: dict) -> tuple[dict | None, str | None]:
    try:
        languages = LANGUAGES.get(record.get("language"), DEFAULT_LANGUAGES)
        pdf = pdfium.PdfDocument(_settings["data_dir"] / record["file"])
        pages = []
        try:
            for index in range(len(pdf)):
                image = pdf[index].render(scale=_settings["dpi"] / 72).to_pil()
                pages.append({"page": index, **recognizer(languages).recognize(image)})
        finally:
            pdf.close()
        result = {"id": record["id"], "dpi": _settings["dpi"], "languages": languages, "pages": pages}
        return result, None
    except Exception as error:
        return None, f"{record['id']}: {type(error).__name__}: {error}"


def read_records(path: Path, limit: int | None) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tessdata-dir", type=Path, default=DEFAULT_TESSDATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    log = setup_logging(__file__)

    data_dir = args.data_dir.resolve()
    unified_dir = data_dir / "unified"
    out_dir = (args.out_dir or unified_dir).resolve()
    inputs = sorted(unified_dir.glob("*/*/*_hf_partial.jsonl"))
    log.info(f"{len(inputs)} Eingabedateien, {args.workers} Prozesse, {args.dpi} dpi")

    with Pool(args.workers, initializer=init_worker,
              initargs=(data_dir, args.tessdata_dir.resolve(), args.dpi)) as pool:
        for input_path in inputs:
            relative = input_path.parent.relative_to(unified_dir)
            document_type, source = relative.parts
            target = unified_file(out_dir, document_type, source, "ocr_words")
            target.parent.mkdir(parents=True, exist_ok=True)
            records = read_records(input_path, args.limit)

            done = failed = 0
            with target.open("w", encoding="utf-8") as handle:
                for result, error in pool.imap(process, records, chunksize=2):
                    if error is not None:
                        failed += 1
                        log.warning(f"Fehler: {error}")
                        continue
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    done += 1
                    if done % 100 == 0:
                        log.info(f"{relative.as_posix()}: {done}/{len(records)}")
            log.info(f"{relative.as_posix()}: {done} erkannt, {failed} Fehler -> {target}")


if __name__ == "__main__":
    main()
