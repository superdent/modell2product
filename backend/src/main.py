from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status

from api_models import DocumentType, ExtractionResult, Health, ModelInfo
from model_store import MODEL_ALIAS, load_models

NOT_IMPLEMENTED = {status.HTTP_501_NOT_IMPLEMENTED: {"description": "Noch nicht umgesetzt"}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models()
    yield


app = FastAPI(title="Belegerkennung", version="0.1.0", lifespan=lifespan)


def not_implemented() -> None:
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="Noch nicht umgesetzt")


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


@app.get("/v1/models", response_model=list[ModelInfo], summary="Geladene Modelle")
def models(request: Request) -> list[ModelInfo]:
    return model_infos(request)


@app.post("/v1/models/reload", response_model=list[ModelInfo], summary="Freigegebene Modelle neu laden")
def reload_models(request: Request) -> list[ModelInfo]:
    request.app.state.models = {**request.app.state.models, **load_models()}
    return model_infos(request)


@app.post("/v1/extract", response_model=ExtractionResult, summary="Einzelnen Beleg auswerten", responses=NOT_IMPLEMENTED)
def extract(
    file: UploadFile = File(description="PDF, PNG oder JPEG"),
    document_type: DocumentType = Query(),
) -> ExtractionResult:
    not_implemented()
