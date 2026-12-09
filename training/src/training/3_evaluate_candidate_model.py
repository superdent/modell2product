import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared" / "src"))

from field_extraction import display_value, extract_fields, matches_annotation, model_fields, same_value
from log_setup import setup_logging
from pipeline_data import FIELD_LABELS, MODEL_FILE, MODELS_DIR, REPORT_ROOT, TYPE_LABELS, latest_model_version, load_records, load_split
from rule_baseline import baseline_fields

OUTCOMES = ["richtig", "richtig leer", "falsch", "fehlt", "zu viel"]
OUTCOME_COLORS = ["tab:green", "lightgreen", "tab:red", "tab:orange", "tab:purple"]
METHODS = ["Regelverfahren", "Kandidatenmodell"]


def outcome(field_type: str, predicted: str | list[str] | None, annotations: list[dict]) -> str:
    if not annotations:
        return "richtig leer" if predicted is None else "zu viel"
    if predicted is None:
        return "fehlt"
    return "richtig" if matches_annotation(field_type, predicted, annotations) else "falsch"


def evaluate_model(target: Path, log) -> tuple[pd.DataFrame, dict]:
    with (target / MODEL_FILE).open("rb") as handle:
        bundle = pickle.load(handle)
    spec = yaml.safe_load((target / "fields.yaml").read_text(encoding="utf-8"))
    rows, chosen = [], {}
    for document_type in bundle["document_types"]:
        split = load_split(document_type)
        test_ids = set(split.loc[split["subset"] == "test", "id"])
        documents = [record for record in load_records(document_type) if record["id"] in test_ids]
        started = time.perf_counter()
        for record in documents:
            predictions = {"Kandidatenmodell": extract_fields(bundle, record, spec), "Regelverfahren": baseline_fields(record, spec)}
            for method, values in predictions.items():
                for field in spec["fields"]:
                    name = field["name"]
                    annotations = record["fields"].get(name, [])
                    rows.append({"document_type": document_type, "method": method, "id": record["id"], "field": name,
                                 "predicted": display_value(values[name]), "annotated": " | ".join(entry["text"] for entry in annotations),
                                 "outcome": outcome(field["type"], values[name], annotations)})
            chosen[record["id"]] = (record, predictions["Kandidatenmodell"])
        log.info(f"{document_type}: {len(documents)} Testdokumente ausgewertet in {time.perf_counter() - started:.0f} s")
    return pd.DataFrame(rows), {"spec": spec, "chosen": chosen}


def metrics_table(counts: pd.DataFrame) -> pd.DataFrame:
    metrics = pd.DataFrame(index=counts.index)
    metrics["TP"] = counts["richtig"]
    metrics["TN"] = counts["richtig leer"]
    metrics["FP"] = counts["zu viel"] + counts["falsch"]
    metrics["FN"] = counts["fehlt"] + counts["falsch"]
    metrics["davon falsch"] = counts["falsch"]
    metrics["Genauigkeit"] = (metrics["TP"] + metrics["TN"]) / counts.sum(axis=1)
    metrics["Precision"] = metrics["TP"] / (metrics["TP"] + metrics["FP"]).replace(0, np.nan)
    metrics["Recall"] = metrics["TP"] / (metrics["TP"] + metrics["FN"]).replace(0, np.nan)
    metrics["F1"] = 2 * metrics["Precision"] * metrics["Recall"] / (metrics["Precision"] + metrics["Recall"]).replace(0, np.nan)
    return metrics.round(3)


def plot_accuracy(metrics: pd.DataFrame, document_types: list[str], report_dir: Path) -> None:
    comparison = metrics["Genauigkeit"].unstack("method").reindex(columns=METHODS)
    figure, axes = plt.subplots(1, len(document_types), figsize=(6 * len(document_types), 5), sharey=True, squeeze=False)
    for axis, document_type in zip(axes[0], document_types):
        (100 * comparison.xs(TYPE_LABELS[document_type], level="Dokumenttyp")).plot.bar(ax=axis, rot=30)
        axis.set_title(f"{TYPE_LABELS[document_type]}: Genauigkeit je Feld")
        axis.set_xlabel("")
        axis.set_ylabel("Genauigkeit auf der Testmenge (%)")
        axis.set_ylim(0, 100)
        for container in axis.containers:
            axis.bar_label(container, fmt="%.0f", fontsize=8)
    figure.tight_layout()
    figure.savefig(report_dir / "accuracy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_outcomes(counts: pd.DataFrame, report_dir: Path) -> None:
    share = 100 * counts.xs("Kandidatenmodell", level="method")
    share = share.div(share.sum(axis=1), axis=0)
    share.index = [f"{document_type}: {field}" for document_type, field in share.index]
    axis = share.plot.barh(stacked=True, figsize=(10, 7), color=OUTCOME_COLORS)
    axis.invert_yaxis()
    axis.set_xlabel("Anteil der Testdokumente (%)")
    axis.set_title("Kandidatenmodell: Ergebnis je Feld auf der Testmenge")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    axis.figure.savefig(report_dir / "outcomes_by_field.png", dpi=150, bbox_inches="tight")
    plt.close(axis.figure)


def plot_document_confusion(counts: pd.DataFrame, document_type: str, fields: list[str], report_dir: Path) -> None:
    model_counts = counts.xs("Kandidatenmodell", level="method")
    figure, axes = plt.subplots(1, len(fields), figsize=(4 * len(fields), 3.2), squeeze=False)
    for axis, field in zip(axes[0], fields):
        values = model_counts.loc[(TYPE_LABELS[document_type], FIELD_LABELS[field])]
        matrix = np.array([[values["richtig"], values["falsch"], values["fehlt"]],
                           [0, values["zu viel"], values["richtig leer"]]])
        axis.imshow(matrix, cmap="Blues")
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(column, row, int(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "black")
        axis.set_xticks(range(3), ["richtiger Wert", "falscher Wert", "kein Wert"], rotation=30, ha="right")
        axis.set_yticks(range(2), ["Wert annotiert", "kein Wert annotiert"])
        axis.set_title(FIELD_LABELS[field])
    figure.suptitle(f"{TYPE_LABELS[document_type]}: Annotation gegen Vorhersage je Dokument")
    figure.tight_layout()
    figure.savefig(report_dir / f"confusion_documents_{document_type}.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def field_confusion(details: dict, document_type: str, report_dir: Path, log) -> None:
    field_types = {field["name"]: field["type"] for field in model_fields(details["spec"])}
    true_labels, predicted_labels = [], []
    for record, predictions in details["chosen"].values():
        if record["document_type"] != document_type:
            continue
        for field, text in predictions.items():
            if text is None or field not in field_types:
                continue
            matches = [name for name in [field, *[other for other in field_types if other != field]]
                       if any(same_value(field_types[name], text, entry["text"]) for entry in record["fields"].get(name, []))]
            true_labels.append(FIELD_LABELS[matches[0]] if matches else "kein Feld")
            predicted_labels.append(FIELD_LABELS[field])
    if not true_labels:
        log.info(f"{document_type}: keine gewählten Werte auf der Testmenge")
        return
    labels = [FIELD_LABELS[field] for field in field_types] + ["kein Feld"]
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(report_dir / f"confusion_fields_{document_type}.csv")
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=30)
    axis.set_xlabel("vom Modell gewähltes Feld")
    axis.set_ylabel("annotiertes Feld mit diesem Wert")
    axis.set_title(f"{TYPE_LABELS[document_type]}: Welche Werte wählt das Modell?")
    figure.savefig(report_dir / f"confusion_fields_{document_type}.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=None)
    args = parser.parse_args()
    log = setup_logging(__file__)

    try:
        version = args.version or latest_model_version()
        targets = sorted(path.parent for path in MODELS_DIR.glob(f"*/*/{version}/{MODEL_FILE}"))
        if not targets:
            raise FileNotFoundError(f"Kein Kandidatenmodell mit Version {version} unter {MODELS_DIR}")
        report_dir = REPORT_ROOT / version
        report_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Modellversion {version}, Berichte -> {report_dir}")

        results, details = [], []
        for target in targets:
            log.info(f"Modell {target}")
            frame, detail = evaluate_model(target, log)
            results.append(frame)
            details.append(detail)
    except FileNotFoundError as error:
        log.error(str(error))
        sys.exit(1)

    results = pd.concat(results, ignore_index=True)
    results["Dokumenttyp"] = results["document_type"].map(TYPE_LABELS)
    results["Feld"] = results["field"].map(FIELD_LABELS)
    results.to_csv(report_dir / "test_results.csv", index=False)

    counts = results.pivot_table(index=["Dokumenttyp", "Feld", "method"], columns="outcome", values="id",
                                 aggfunc="size", fill_value=0, sort=False).reindex(columns=OUTCOMES, fill_value=0)
    metrics = metrics_table(counts)
    metrics.to_csv(report_dir / "test_metrics.csv")
    for (document_type, field, method), row in metrics.iterrows():
        log.info(f"{document_type} {field} {method}: Genauigkeit {row['Genauigkeit']:.3f}")

    document_types = list(dict.fromkeys(results["document_type"]))
    plot_accuracy(metrics, document_types, report_dir)
    plot_outcomes(counts, report_dir)
    for detail in details:
        fields = [field["name"] for field in detail["spec"]["fields"]]
        for document_type in dict.fromkeys(record["document_type"] for record, _ in detail["chosen"].values()):
            plot_document_confusion(counts, document_type, fields, report_dir)
            field_confusion(detail, document_type, report_dir, log)

    latest = REPORT_ROOT / "latest"
    shutil.rmtree(latest, ignore_errors=True)
    shutil.copytree(report_dir, latest)
    (latest / "version.txt").write_text(version, encoding="utf-8")
    log.info(f"Berichte von Version {version} -> {latest}")


if __name__ == "__main__":
    main()
