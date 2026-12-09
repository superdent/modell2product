from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status

from settings import DATE_ORDER, MAX_FILE_BYTES

from api_models import DocumentType, ExtractedFields, ExtractionResult, Health, ModelInfo, Plausibility
from document_reader import DocumentReader, UnreadableDocument, UnsupportedDocument
from field_extraction import extract_fields
from field_formatting import format_fields
from model_store import MODEL_ALIAS, LoadedModel, load_models
from plausibility import check

EXTRACT_ERRORS = {
    status.HTTP_413_CONTENT_TOO_LARGE: {"description": "Datei zu groß"},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"description": "Kein PDF, PNG oder JPEG"},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Datei nicht lesbar oder kein Text erkannt"},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Kein Modell für den Dokumenttyp geladen"},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models()
    app.state.reader = DocumentReader()
    yield


app = FastAPI(title="Belegerkennung", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=Health, summary="Health Check")
def health() -> Health:
    return Health(status="ok")


def model_infos(request: Request) -> list[ModelInfo]:
    return [
        ModelInfo(
            model_type=model.model_type,
            registered_name=model.registered_name,
            alias=MODEL_ALIAS,
            version=model.registry_version,
            training_version=model.training_version,
            document_types=model.document_types,
            fields=[field["name"] for field in model.spec["fields"]],
        )
        for model in request.app.state.models.values()
    ]


def model_for(request: Request, document_type: DocumentType) -> LoadedModel:
    for model in request.app.state.models.values():
        if document_type.value in model.document_types:
            return model
    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"Kein Modell für {document_type.value} geladen")


@app.get("/v1/models", response_model=list[ModelInfo], summary="Geladene Modelle")
def models(request: Request) -> list[ModelInfo]:
    return model_infos(request)


@app.post("/v1/models/reload", response_model=list[ModelInfo], summary="Freigegebene Modelle neu laden")
def reload_models(request: Request) -> list[ModelInfo]:
    request.app.state.models = {**request.app.state.models, **load_models()}
    return model_infos(request)


@app.post("/v1/extract", response_model=ExtractionResult, summary="Einzelnen Beleg auswerten", responses=EXTRACT_ERRORS)
def extract(
    request: Request,
    file: UploadFile = File(description="PDF, PNG oder JPEG"),
    document_type: DocumentType = Query(),
) -> ExtractionResult:
    model = model_for(request, document_type)
    content = file.file.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=f"Maximal {MAX_FILE_BYTES} Bytes")
    try:
        record, notes = request.app.state.reader.read(content, document_type.value)
    except UnsupportedDocument as error:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(error)) from error
    except UnreadableDocument as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)) from error
    values, format_notes = format_fields(extract_fields(model.bundle, record, model.spec), model.spec, DATE_ORDER)
    return ExtractionResult(
        filename=file.filename or "",
        document_type=document_type,
        model_version=f"{model.registered_name}/{model.registry_version}",
        fields=ExtractedFields(**values),
        plausibility=Plausibility(**check(values)),
        notes=notes + format_notes,
    )
