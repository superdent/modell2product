from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status

from api_models import DocumentType, ExtractionResult, Health, ModelInfo

NOT_IMPLEMENTED = {status.HTTP_501_NOT_IMPLEMENTED: {"description": "Noch nicht umgesetzt"}}

app = FastAPI(title="Belegerkennung", version="0.1.0")


def not_implemented() -> None:
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="Noch nicht umgesetzt")


@app.get("/health", response_model=Health, summary="Health Check")
def health() -> Health:
    return Health(status="ok")


@app.get("/v1/models", response_model=list[ModelInfo], summary="Geladene Modelle", responses=NOT_IMPLEMENTED)
def models() -> list[ModelInfo]:
    not_implemented()


@app.post("/v1/extract", response_model=ExtractionResult, summary="Einzelnen Beleg auswerten", responses=NOT_IMPLEMENTED)
def extract(
    file: UploadFile = File(description="PDF, PNG oder JPEG"),
    document_type: DocumentType = Query(),
) -> ExtractionResult:
    not_implemented()
