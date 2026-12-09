import io
import json
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

import document_folders
from batch_run import execute, next_daily_run
from document_folders import save_run_time, saved_run_time, store_upload

EXTRACTION = {
    "filename": "a.pdf",
    "document_type": "invoice",
    "model_version": "belegerkennung-invoice/1",
    "fields": {"document_number": "1"},
    "plausibility": {"net_plus_tax_equals_total": None, "tax_matches_rates": None, "iban_checksum_valid": None},
    "notes": [],
}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(document_folders, "DATA_DIR", tmp_path)
    return tmp_path


def backend(status_code: int, body: dict) -> httpx.Client:
    return httpx.Client(base_url="http://backend", transport=httpx.MockTransport(lambda request: httpx.Response(status_code, json=body)))


def run_result(client: httpx.Client) -> dict:
    return json.loads(execute("manual", client).read_text(encoding="utf-8"))


def test_same_name_gets_number(data_dir):
    store_upload("rechnung.pdf", b"1", "invoice")
    store_upload("rechnung.pdf", b"2", "invoice")
    assert sorted(path.name for path in (data_dir / "inbox" / "invoice").iterdir()) == ["rechnung.pdf", "rechnung_1.pdf"]


def test_zip_is_unpacked():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ordner/a.pdf", b"1")
        archive.writestr("notiz.txt", b"2")
    assert store_upload("belege.zip", buffer.getvalue(), "order") == (["a.pdf"], ["notiz.txt"])


def test_processed_document_gets_free_name(data_dir):
    store_upload("a.pdf", b"1", "invoice")
    (data_dir / "processed" / "invoice").mkdir(parents=True)
    (data_dir / "processed" / "invoice" / "a.pdf").write_bytes(b"0")
    document = run_result(backend(200, EXTRACTION))["documents"][0]
    assert document["status"] == "ok"
    assert document["stored_as"] == "processed/invoice/a_1.pdf"
    assert document["plausibility"] == EXTRACTION["plausibility"]


def test_rejected_document_goes_to_failed():
    store_upload("a.pdf", b"1", "credit_note")
    document = run_result(backend(422, {"detail": "kein Text erkannt"}))["documents"][0]
    assert document["status"] == "failed"
    assert document["stored_as"] == "failed/credit_note/a.pdf"


def test_unavailable_backend_keeps_document_in_inbox(data_dir):
    store_upload("a.pdf", b"1", "order")
    result = run_result(backend(503, {"detail": "Kein Modell"}))
    assert result["documents"] == [] and result["aborted"]
    assert (data_dir / "inbox" / "order" / "a.pdf").exists()


def test_next_daily_run():
    zone = ZoneInfo("Europe/Berlin")
    assert next_daily_run(datetime(2026, 12, 6, 1, 0, tzinfo=zone), "02:00") == datetime(2026, 12, 6, 2, 0, tzinfo=zone)
    assert next_daily_run(datetime(2026, 12, 6, 2, 0, tzinfo=zone), "02:00") == datetime(2026, 12, 7, 2, 0, tzinfo=zone)


def test_run_time_is_saved():
    assert saved_run_time("02:00") == "02:00"
    save_run_time("13:30")
    assert saved_run_time("02:00") == "13:30"
