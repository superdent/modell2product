import asyncio
import json
import math
import re
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from batch_run import RunInProgress, log, next_daily_run, run_batch, run_lock, run_locked
from batch_settings import DAILY_RUN_TIME, DOCUMENT_TYPES, TIME_ZONE
from document_folders import INBOX, RESULTS, folder, inbox_files, result_files, save_run_time, saved_run_time, store_upload

TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parent / "templates")
TRIGGERS = {"daily": "Täglicher Lauf", "manual": "Manuell"}
DISPLAY_FORMAT = "%d.%m.%Y %H:%M"
INBOX_LIST_LIMIT = 100
RUN_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


async def daily_runs(app: FastAPI) -> None:
    reference = datetime.now(TIME_ZONE)
    while True:
        target = next_daily_run(max(datetime.now(TIME_ZONE), reference), saved_run_time(DAILY_RUN_TIME))
        app.state.next_run = target
        app.state.schedule_changed.clear()
        try:
            await asyncio.wait_for(app.state.schedule_changed.wait(), timeout=max(0.0, target.timestamp() - time.time()))
            continue
        except TimeoutError:
            pass
        reference = target
        try:
            await asyncio.to_thread(run_batch, "daily")
        except RunInProgress:
            log.warning("Täglicher Lauf übersprungen, ein Lauf ist aktiv")
        except Exception:
            log.exception("Täglicher Lauf fehlgeschlagen")


@asynccontextmanager
async def lifespan(app: FastAPI):
    for document_type in DOCUMENT_TYPES:
        folder(INBOX, document_type)
    app.state.next_run = next_daily_run(datetime.now(TIME_ZONE), saved_run_time(DAILY_RUN_TIME))
    app.state.schedule_changed = asyncio.Event()
    scheduler = asyncio.create_task(daily_runs(app))
    yield
    scheduler.cancel()


app = FastAPI(title="Belegverarbeitung", version="0.1.0", lifespan=lifespan)


def redirect(message: str) -> RedirectResponse:
    return RedirectResponse(f"/?{urlencode({'message': message})}", status_code=status.HTTP_303_SEE_OTHER)


def run_summary(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    statuses = [document["status"] for document in result["documents"]]
    return {
        "name": path.name,
        "trigger": TRIGGERS.get(result["trigger"], result["trigger"]),
        "started": datetime.fromisoformat(result["started"]).strftime(DISPLAY_FORMAT),
        "ok": statuses.count("ok"),
        "failed": statuses.count("failed"),
        "aborted": result["aborted"],
    }


def file_entry(path: Path) -> dict:
    stat = path.stat()
    return {
        "name": path.name,
        "size": f"{math.ceil(stat.st_size / 1024)} KB",
        "uploaded": datetime.fromtimestamp(stat.st_mtime, TIME_ZONE).strftime(DISPLAY_FORMAT),
    }


def manual_run() -> None:
    try:
        run_locked("manual")
    except Exception:
        log.exception("Manueller Lauf fehlgeschlagen")


@app.get("/health", summary="Health Check")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request, message: str | None = None):
    return TEMPLATES.TemplateResponse(request, "index.html", {
        "message": message,
        "document_types": DOCUMENT_TYPES,
        "inbox": {document_type: len(inbox_files(document_type)) for document_type in DOCUMENT_TYPES},
        "run_time": saved_run_time(DAILY_RUN_TIME),
        "next_run": request.app.state.next_run.strftime(DISPLAY_FORMAT),
        "running": run_lock.locked(),
        "runs": [run_summary(path) for path in result_files()],
    })


@app.get("/inbox", response_class=HTMLResponse, include_in_schema=False)
def inbox(request: Request):
    listings = {}
    for document_type in DOCUMENT_TYPES:
        files = inbox_files(document_type)
        listings[document_type] = {"total": len(files), "files": [file_entry(path) for path in files[:INBOX_LIST_LIMIT]]}
    return TEMPLATES.TemplateResponse(request, "inbox.html", {
        "document_types": DOCUMENT_TYPES,
        "listings": listings,
        "limit": INBOX_LIST_LIMIT,
    })


@app.post("/upload", include_in_schema=False)
async def upload(files: list[UploadFile] = File(), document_type: str = Form()) -> RedirectResponse:
    if document_type not in DOCUMENT_TYPES:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Unbekannte Belegart {document_type}")
    stored, skipped = [], []
    for file in files:
        if not file.filename:
            continue
        try:
            names, ignored = store_upload(file.filename, await file.read(), document_type)
        except zipfile.BadZipFile:
            skipped.append(file.filename)
            continue
        stored += names
        skipped += ignored
    message = f"{len(stored)} Belege als {DOCUMENT_TYPES[document_type]} abgelegt"
    if skipped:
        message += f", übersprungen: {', '.join(skipped)}"
    return redirect(message)


@app.post("/schedule", include_in_schema=False)
async def schedule(request: Request, run_time: str = Form()) -> RedirectResponse:
    if not RUN_TIME.fullmatch(run_time):
        return redirect(f"Ungültige Uhrzeit {run_time}")
    save_run_time(run_time)
    request.app.state.next_run = next_daily_run(datetime.now(TIME_ZONE), run_time)
    request.app.state.schedule_changed.set()
    return redirect(f"Täglicher Lauf um {run_time} Uhr")


@app.post("/run", include_in_schema=False)
def start_run() -> RedirectResponse:
    if not run_lock.acquire(blocking=False):
        return redirect("Ein Lauf ist bereits aktiv")
    threading.Thread(target=manual_run, daemon=True).start()
    return redirect("Lauf gestartet")


@app.get("/results/{name}", include_in_schema=False)
def result(name: str) -> FileResponse:
    path = folder(RESULTS) / name
    if path.suffix != ".json" or path.name != name or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ergebnis nicht gefunden")
    return FileResponse(path, media_type="application/json", filename=name)
