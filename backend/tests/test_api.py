import pytest
from fastapi.testclient import TestClient

import main
from document_reader import DocumentReader
from model_store import LoadedModel

INVOICE_MODEL = LoadedModel(
    model_type="invoice",
    registered_name="belegerkennung-invoice",
    registry_version="1",
    training_version="8",
    spec={"fields": [{"name": "document_number", "type": "identifier"}]},
    bundle={"document_types": ["invoice", "credit_note"]},
)


@pytest.fixture
def client():
    main.app.state.models = {"invoice": INVOICE_MODEL}
    main.app.state.reader = DocumentReader()
    return TestClient(main.app)


def extract(client, content: bytes, document_type: str = "invoice"):
    return client.post("/v1/extract", params={"document_type": document_type},
                       files={"file": ("beleg.pdf", content, "application/pdf")})


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert [model["registered_name"] for model in response.json()] == ["belegerkennung-invoice"]


def test_extract_without_model(client):
    assert extract(client, b"%PDF-1.4", "order").status_code == 503


def test_extract_unsupported_format(client):
    assert extract(client, b"kein Beleg").status_code == 415


def test_extract_broken_pdf(client):
    assert extract(client, b"%PDF-1.4 kaputt").status_code == 422


def test_extract_too_large(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_FILE_BYTES", 10)
    assert extract(client, b"%PDF-1.4 zu lang").status_code == 413


def test_extract_invalid_document_type(client):
    assert extract(client, b"%PDF-1.4", "receipt").status_code == 422
