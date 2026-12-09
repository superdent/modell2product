import logging
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from field_extraction import CANDIDATE_FEATURES

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:18002")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "production")
REGISTERED_MODELS = {"invoice": "belegerkennung-invoice", "order": "belegerkennung-order"}
MODEL_FILE = "candidate_model.pkl"

log = logging.getLogger("uvicorn.error")


@dataclass
class LoadedModel:
    model_type: str
    registered_name: str
    registry_version: str
    training_version: str | None
    spec: dict
    bundle: dict

    @property
    def document_types(self) -> list[str]:
        return self.bundle["document_types"]


def load_model(client: MlflowClient, model_type: str, registered_name: str) -> LoadedModel:
    version = client.get_model_version_by_alias(registered_name, MODEL_ALIAS)
    path = Path(mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path="model",
        dst_path=tempfile.mkdtemp(prefix=f"{model_type}-"),
        tracking_uri=TRACKING_URI,
    ))
    with (path / MODEL_FILE).open("rb") as handle:
        bundle = pickle.load(handle)
    if bundle.get("feature_names") != CANDIDATE_FEATURES:
        raise ValueError(f"Version {version.version} passt nicht zu den Merkmalen dieses Backends, neues Training nötig")
    spec = yaml.safe_load((path / "fields.yaml").read_text(encoding="utf-8"))
    return LoadedModel(model_type, registered_name, str(version.version), version.tags.get("version"), spec, bundle)


def load_models() -> dict[str, LoadedModel]:
    client = MlflowClient(tracking_uri=TRACKING_URI)
    models = {}
    for model_type, registered_name in REGISTERED_MODELS.items():
        try:
            model = load_model(client, model_type, registered_name)
        except (MlflowException, OSError, pickle.UnpicklingError, KeyError, ValueError) as error:
            log.error(f"{registered_name}@{MODEL_ALIAS} nicht geladen: {error}")
            continue
        models[model_type] = model
        log.info(f"{registered_name}@{MODEL_ALIAS}: Version {model.registry_version}, "
                 f"Training {model.training_version}, Dokumenttypen {', '.join(model.document_types)}")
    return models
