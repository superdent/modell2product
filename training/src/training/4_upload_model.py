import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from log_setup import setup_logging
from pipeline_data import FIELD_LABELS, MODEL_FILE, MODELS_DIR, REPORT_ROOT, TYPE_LABELS, latest_model_version

DEFAULT_TRACKING_URI = "http://localhost:18002"
EXPERIMENT = "belegerkennung"
REGISTERED_MODEL_PREFIX = "belegerkennung-"
METHOD_KEYS = {"Kandidatenmodell": "model", "Regelverfahren": "rules"}
METRIC_COLUMNS = {"Genauigkeit": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}


def model_dirs(version: str) -> list[Path]:
    return sorted(path.parent for path in MODELS_DIR.glob(f"*/*/{version}/{MODEL_FILE}"))


def test_metrics(report_dir: Path, document_types: list[str]) -> dict[str, float]:
    path = report_dir / "test_metrics.csv"
    if not path.exists():
        return {}
    type_keys = {label: key for key, label in TYPE_LABELS.items()}
    field_keys = {label: key for key, label in FIELD_LABELS.items()}
    metrics = {}
    for row in pd.read_csv(path).to_dict(orient="records"):
        document_type = type_keys.get(row["Dokumenttyp"])
        if document_type not in document_types:
            continue
        for column, name in METRIC_COLUMNS.items():
            if pd.notna(row[column]):
                metrics[f"test.{document_type}.{field_keys[row['Feld']]}.{METHOD_KEYS[row['method']]}.{name}"] = float(row[column])
    return metrics


def ensure_registered_model(client: MlflowClient, name: str) -> None:
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name)


def upload(target: Path, version: str, report_dir: Path, client: MlflowClient, log) -> None:
    model_type = target.parent.parent.name
    summary = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
    params = {"version": version, "document_types": ",".join(summary["document_types"])}
    for field, settings in summary["settings"].items():
        params.update({f"{field}.{key}": value for key, value in settings.items()})
    metrics = {f"cv.{field}.accuracy": value for field, value in summary["cross_validation_accuracy"].items()}
    metrics.update(test_metrics(report_dir, summary["document_types"]))

    with mlflow.start_run(run_name=f"{model_type}-{version}", tags={"model_type": model_type, "version": version}) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(target), artifact_path="model")
        if report_dir.exists():
            mlflow.log_artifacts(str(report_dir), artifact_path="report")
    log.info(f"{model_type}: Lauf {run.info.run_id} mit {len(params)} Parametern und {len(metrics)} Kennzahlen")

    name = f"{REGISTERED_MODEL_PREFIX}{model_type}"
    ensure_registered_model(client, name)
    model_version = client.create_model_version(name, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id,
                                                tags={"version": version})
    log.info(f"{model_type}: registriert als {name} Version {model_version.version}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=None)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    args = parser.parse_args()
    log = setup_logging(__file__)

    try:
        version = args.version or latest_model_version()
        targets = model_dirs(version)
        if not targets:
            raise FileNotFoundError(f"Kein Kandidatenmodell mit Version {version} unter {MODELS_DIR}")
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        client = MlflowClient()
        log.info(f"Modellversion {version} -> {args.tracking_uri}")
        for target in targets:
            upload(target, version, REPORT_ROOT / version, client, log)
    except (FileNotFoundError, MlflowException) as error:
        log.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
