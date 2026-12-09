import json
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from batch_settings import BACKEND_TIMEOUT_SECONDS, BACKEND_URL, DOCUMENT_TYPES, TIME_ZONE
from document_folders import FAILED, PROCESSED, RESULTS, folder, free_path, inbox_files, move, relative

log = logging.getLogger("uvicorn.error")
run_lock = threading.Lock()


class RunInProgress(Exception):
    pass


class BackendUnavailable(Exception):
    pass


def next_daily_run(now: datetime, run_time: str) -> datetime:
    hour, minute = (int(part) for part in run_time.split(":"))
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return candidate if candidate > now else candidate + timedelta(days=1)


def error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except (ValueError, AttributeError):
        return response.text


def process_document(client: httpx.Client, path: Path, document_type: str) -> dict:
    try:
        with path.open("rb") as file:
            response = client.post("/v1/extract", params={"document_type": document_type}, files={"file": (path.name, file)})
    except httpx.TransportError as error:
        raise BackendUnavailable(f"Backend nicht erreichbar: {error}") from error
    if response.status_code >= 500:
        raise BackendUnavailable(f"Backend meldet {response.status_code}: {error_detail(response)}")
    entry = {"filename": path.name, "document_type": document_type}
    if response.is_success:
        extraction = response.json()
        target = move(path, PROCESSED, document_type)
        return {**entry, "stored_as": relative(target), "status": "ok", "model_version": extraction["model_version"],
                "fields": extraction["fields"], "plausibility": extraction["plausibility"], "notes": extraction["notes"]}
    target = move(path, FAILED, document_type)
    return {**entry, "stored_as": relative(target), "status": "failed", "error": f"{response.status_code}: {error_detail(response)}"}


def execute(trigger: str, client: httpx.Client | None = None) -> Path | None:
    pending = [(document_type, path) for document_type in DOCUMENT_TYPES for path in inbox_files(document_type)]
    if not pending:
        log.info("Lauf %s: keine Belege im Eingang", trigger)
        return None
    started = datetime.now(TIME_ZONE)
    documents, aborted = [], None
    with client or httpx.Client(base_url=BACKEND_URL, timeout=BACKEND_TIMEOUT_SECONDS) as http:
        for number, (document_type, path) in enumerate(pending, start=1):
            log.info("Lauf %s: %d/%d %s/%s", trigger, number, len(pending), document_type, path.name)
            try:
                documents.append(process_document(http, path, document_type))
            except BackendUnavailable as error:
                aborted = str(error)
                log.error("Lauf %s abgebrochen: %s", trigger, aborted)
                break
    result = {
        "trigger": trigger,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(TIME_ZONE).isoformat(timespec="seconds"),
        "aborted": aborted,
        "documents": documents,
    }
    target = free_path(folder(RESULTS), f"{started:%Y-%m-%d_%H-%M-%S}.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Lauf %s beendet: %s", trigger, target.name)
    return target


def run_locked(trigger: str) -> Path | None:
    try:
        return execute(trigger)
    finally:
        run_lock.release()


def run_batch(trigger: str) -> Path | None:
    if not run_lock.acquire(blocking=False):
        raise RunInProgress()
    return run_locked(trigger)
