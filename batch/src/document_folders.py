import io
import zipfile
from pathlib import Path, PurePath

from batch_settings import DATA_DIR, DOCUMENT_TYPES, SUPPORTED_SUFFIXES

INBOX = "inbox"
PROCESSED = "processed"
FAILED = "failed"
RESULTS = "results"
RUN_TIME_FILE = "daily_run_time.txt"


def folder(area: str, document_type: str | None = None) -> Path:
    path = DATA_DIR / area / document_type if document_type else DATA_DIR / area
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative(path: Path) -> str:
    return path.relative_to(DATA_DIR).as_posix()


def free_path(directory: Path, filename: str) -> Path:
    candidate = directory / PurePath(filename).name
    stem, suffix, number = candidate.stem, candidate.suffix, 0
    while candidate.exists():
        number += 1
        candidate = directory / f"{stem}_{number}{suffix}"
    return candidate


def move(path: Path, area: str, document_type: str) -> Path:
    target = free_path(folder(area, document_type), path.name)
    path.replace(target)
    return target


def inbox_files(document_type: str) -> list[Path]:
    return sorted(path for path in folder(INBOX, document_type).iterdir() if path.is_file())


def result_files() -> list[Path]:
    return sorted(folder(RESULTS).glob("*.json"), reverse=True)


def saved_run_time(default: str) -> str:
    path = DATA_DIR / RUN_TIME_FILE
    return path.read_text(encoding="utf-8").strip() if path.is_file() else default


def save_run_time(run_time: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / RUN_TIME_FILE).write_text(run_time, encoding="utf-8")


def supported(filename: str) -> bool:
    return PurePath(filename).suffix.lower() in SUPPORTED_SUFFIXES


def unpack_zip(content: bytes) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return [
            (PurePath(info.filename).name, archive.read(info))
            for info in archive.infolist()
            if not info.is_dir() and not info.filename.startswith("__MACOSX/") and not PurePath(info.filename).name.startswith(".")
        ]


def store_upload(filename: str, content: bytes, document_type: str) -> tuple[list[str], list[str]]:
    if document_type not in DOCUMENT_TYPES:
        raise ValueError(f"Unbekannte Belegart {document_type}")
    entries = unpack_zip(content) if PurePath(filename).suffix.lower() == ".zip" else [(filename, content)]
    stored, skipped = [], []
    for name, data in entries:
        if supported(name):
            target = free_path(folder(INBOX, document_type), name)
            target.write_bytes(data)
            stored.append(target.name)
        else:
            skipped.append(name)
    return stored, skipped
