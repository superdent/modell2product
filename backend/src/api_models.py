from enum import Enum

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    invoice = "invoice"
    credit_note = "credit_note"
    order = "order"


class Health(BaseModel):
    status: str


class ModelInfo(BaseModel):
    model_type: str
    registered_name: str
    alias: str
    version: str = Field(description="Version in der Registry")
    training_version: str | None = Field(default=None, description="Version des Trainingslaufs")
    document_types: list[DocumentType]
    fields: list[str]


class ExtractedFields(BaseModel):
    document_number: str | None = None
    date: str | None = Field(default=None, description="ISO 8601")
    total_amount: str | None = Field(default=None, description="Dezimalzahl mit Punkt")
    tax_amount: str | None = Field(default=None, description="Dezimalzahl mit Punkt")
    customer_number: str | None = None


class ExtractionResult(BaseModel):
    filename: str
    document_type: DocumentType
    model_version: str
    fields: ExtractedFields
    notes: list[str] = Field(default_factory=list, description="Hinweise zur Verarbeitung")
