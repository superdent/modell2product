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
    net_amount: str | None = Field(default=None, description="Dezimalzahl mit Punkt")
    tax_rates: list[str] | None = Field(default=None, description="Steuersätze in Prozent, aufsteigend")
    iban: str | None = Field(default=None, description="ohne Leerzeichen")


class Plausibility(BaseModel):
    net_plus_tax_equals_total: bool | None = Field(default=None, description="Nettobetrag plus Steuer ergibt den Gesamtbetrag, leer wenn nicht prüfbar")
    tax_matches_rates: bool | None = Field(default=None, description="Steuer passt zu Nettobetrag und Steuersätzen, leer wenn nicht prüfbar")
    iban_checksum_valid: bool | None = Field(default=None, description="Prüfziffer der IBAN stimmt, leer ohne IBAN")


class ExtractionResult(BaseModel):
    filename: str
    document_type: DocumentType
    model_version: str
    fields: ExtractedFields
    plausibility: Plausibility = Field(description="Nur zur Information, die erkannten Werte werden nicht verändert")
    notes: list[str] = Field(default_factory=list, description="Hinweise zur Verarbeitung")
