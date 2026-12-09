import argparse
import json
import pickle
import shutil
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared" / "src"))

from configuration import MODEL_SPECS_DIR, load_spec
from field_extraction import CANDIDATE_FEATURES, KEYWORDS, document_candidates, model_fields, same_value, word_context
from log_setup import setup_logging
from pipeline_data import (FIELD_LABELS, MODEL_FILE, MODEL_GROUPS, MODEL_LABELS, REPORT_ROOT, TYPE_LABELS,
                           load_records, load_split, model_dir, next_version)

SEED = 42
FOLDS = 5
MAX_ITER = 200
PARAMETER_GRID = {"max_leaf_nodes": [15, 31], "min_samples_leaf": [20, 100]}
THRESHOLDS = np.round(np.concatenate([[0.0, 0.01, 0.02, 0.03], np.arange(0.05, 0.96, 0.05), [0.97, 0.98, 0.99, 1.01]]), 2)


def build_tables(records: list[dict], spec: dict, layouts: pd.Series, log) -> dict[str, dict]:
    fields = model_fields(spec)
    collected = {field["name"]: {"matrix": [], "label": [], "document": [], "texts": []} for field in fields}
    for number, record in enumerate(records, start=1):
        if not record["words"]:
            continue
        context = word_context(record)
        for field in fields:
            matrix, _, texts = document_candidates(context, field["type"], record["document_type"])
            annotations = record["fields"].get(field["name"], [])
            target = collected[field["name"]]
            target["matrix"].append(matrix)
            target["label"] += [any(same_value(field["type"], text, entry["text"]) for entry in annotations) for text in texts]
            target["document"] += [record["id"]] * len(texts)
            target["texts"] += texts
        if number % 500 == 0:
            log.info(f"Kandidaten {number}/{len(records)}")

    tables = {}
    for field, target in collected.items():
        document = np.array(target["document"], dtype=object)
        offsets = {}
        for index, document_id in enumerate(document):
            first, _ = offsets.get(document_id, (index, index))
            offsets[document_id] = (first, index + 1)
        tables[field] = {
            "matrix": np.concatenate(target["matrix"]),
            "label": np.array(target["label"], dtype=bool),
            "document": document,
            "layout": layouts.loc[document].to_numpy(),
            "offsets": offsets,
            "texts": target["texts"],
        }
    return tables


def coverage_rows(tables: dict, records: list[dict]) -> list[dict]:
    rows = []
    for document_type in sorted({record["document_type"] for record in records}):
        documents = [record for record in records if record["document_type"] == document_type]
        ids = {record["id"] for record in documents}
        for field, table in tables.items():
            annotated = [record["id"] for record in documents if record["fields"].get(field)]
            covered = set(table["document"][table["label"]])
            candidates = sum(last - first for document_id, (first, last) in table["offsets"].items() if document_id in ids)
            rows.append({
                "Dokumenttyp": TYPE_LABELS[document_type],
                "Feld": FIELD_LABELS[field],
                "Kandidaten je Dokument": round(candidates / len(documents), 1),
                "annotiert": len(annotated),
                "richtiger Kandidat vorhanden %": round(100 * sum(document_id in covered for document_id in annotated) / max(len(annotated), 1), 1),
            })
    return rows


def layout_weights(table: dict, mask: np.ndarray) -> np.ndarray:
    documents = pd.Series(table["document"][mask])
    layouts = pd.Series(table["layout"][mask])
    documents_per_layout = documents.groupby(layouts).nunique()
    return 1 / layouts.map(documents_per_layout).to_numpy()


def fit_model(table: dict, document_ids, parameters: dict) -> HistGradientBoostingClassifier | None:
    mask = pd.Series(table["document"]).isin(set(document_ids)).to_numpy()
    target = table["label"][mask]
    if target.all() or not target.any():
        return None
    model = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=MAX_ITER, early_stopping=False, random_state=SEED, **parameters)
    return model.fit(table["matrix"][mask], target, sample_weight=layout_weights(table, mask))


def best_candidates(table: dict, model, document_ids: list[str]) -> pd.DataFrame:
    scores = model.predict_proba(table["matrix"])[:, list(model.classes_).index(True)] if model is not None and len(table["label"]) else None
    rows = []
    for document_id in document_ids:
        first, last = table["offsets"].get(document_id, (0, 0))
        if scores is None or first == last:
            rows.append({"probability": 0.0, "has_text": False, "correct": False})
            continue
        best = first + int(scores[first:last].argmax())
        rows.append({"probability": float(scores[best]), "has_text": True, "correct": bool(table["label"][best])})
    return pd.DataFrame(rows)


def accuracy_at(chosen: pd.DataFrame, annotated: np.ndarray, threshold: float) -> float:
    predicted = (chosen["probability"].to_numpy() >= threshold) & chosen["has_text"].to_numpy(dtype=bool)
    correct = chosen["correct"].to_numpy(dtype=bool)
    return float(np.mean(np.where(annotated, predicted & correct, ~predicted)))


def cross_validate(model_type: str, tables: dict, split: pd.DataFrame, annotated_fields: dict, log) -> pd.DataFrame:
    grid = [dict(zip(PARAMETER_GRID, values)) for values in product(*PARAMETER_GRID.values())]
    results = []
    for field, table in tables.items():
        started = time.perf_counter()
        runs = list(product(grid, range(FOLDS)))
        for number, (parameters, fold) in enumerate(runs, start=1):
            log.info(f"{model_type} {field}: Kreuzvalidierung {number}/{len(runs)}")
            train_ids = split.loc[(split["subset"] == "train") & (split["fold"] != fold), "id"]
            validation_ids = list(split.loc[split["fold"] == fold, "id"])
            chosen = best_candidates(table, fit_model(table, train_ids, parameters), validation_ids)
            annotated = np.array([field in annotated_fields[document_id] for document_id in validation_ids], dtype=bool)
            for threshold in THRESHOLDS:
                results.append({"model_type": model_type, "field": field, **parameters, "threshold": threshold,
                                "fold": fold, "accuracy": accuracy_at(chosen, annotated, threshold)})
        log.info(f"{model_type} {field}: Kreuzvalidierung in {time.perf_counter() - started:.0f} s")
    return pd.DataFrame(results)


def train_model_type(model_type: str, version: str, report_dir: Path, log) -> list[dict]:
    members = MODEL_GROUPS[model_type]
    spec = load_spec(model_type)
    records = [record for document_type in members for record in load_records(document_type)]
    split = pd.concat([load_split(document_type) for document_type in members], ignore_index=True)
    missing = {record["id"] for record in records} - set(split["id"])
    if missing:
        raise ValueError(f"{model_type}: {len(missing)} Dokumente fehlen im Split, 1_split_documents.py neu ausführen")
    log.info(f"{model_type}: {len(records)} Dokumente ({', '.join(members)})")

    started = time.perf_counter()
    tables = build_tables(records, spec, split.set_index("id")["layout_id"], log)
    log.info(f"{model_type}: Kandidaten und {len(CANDIDATE_FEATURES)} Merkmale in {time.perf_counter() - started:.0f} s")

    annotated_fields = {record["id"]: {name for name, values in record["fields"].items() if values} for record in records}
    results = cross_validate(model_type, tables, split, annotated_fields, log)
    setting = [*PARAMETER_GRID, "threshold"]
    summary = results.groupby(["field", *setting])["accuracy"].agg(["mean", "std"])
    best_settings = summary["mean"].groupby(level="field").idxmax()

    train_ids = split.loc[split["subset"] == "train", "id"]
    models, thresholds, settings, cv_accuracy, best_rows = {}, {}, {}, {}, []
    for field, table in tables.items():
        best = dict(zip(setting, best_settings[field][1:]))
        parameters = {name: int(best[name]) for name in PARAMETER_GRID}
        thresholds[field] = float(best["threshold"])
        models[field] = fit_model(table, train_ids, parameters)
        settings[field] = {**parameters, "threshold": thresholds[field]}
        cv_accuracy[field] = round(float(summary.loc[best_settings[field], "mean"]), 4)
        best_rows.append({"Modell": MODEL_LABELS[model_type], "Feld": FIELD_LABELS[field], **settings[field],
                          "Genauigkeit": round(cv_accuracy[field], 3), "Streuung": round(float(summary.loc[best_settings[field], "std"]), 3)})
        log.info(f"{model_type} {field}: Endmodell mit {parameters}, Schwelle {thresholds[field]}, Kreuzvalidierung {cv_accuracy[field]:.3f}")

    target = model_dir(model_type, spec["version"], version)
    target.mkdir(parents=True, exist_ok=True)
    with (target / MODEL_FILE).open("wb") as handle:
        pickle.dump({
            "document_types": members,
            "models": models,
            "thresholds": thresholds,
            "feature_names": CANDIDATE_FEATURES,
            "keywords": KEYWORDS,
        }, handle)
    shutil.copyfile(MODEL_SPECS_DIR / model_type / "fields.yaml", target / "fields.yaml")
    (target / "metrics.json").write_text(json.dumps({
        "document_types": members,
        "settings": settings,
        "cross_validation_accuracy": cv_accuracy,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"{model_type}: Modell -> {target}")

    results.to_csv(report_dir / f"cross_validation_{model_type}.csv", index=False)
    pd.DataFrame(coverage_rows(tables, records)).to_csv(report_dir / f"candidate_coverage_{model_type}.csv", index=False)
    return best_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODEL_GROUPS), default=list(MODEL_GROUPS))
    args = parser.parse_args()
    log = setup_logging(__file__)

    version = next_version()
    report_dir = REPORT_ROOT / version
    report_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Modellversion {version}, Modelle {', '.join(args.models)}, Berichte -> {report_dir}")
    try:
        best_rows = [row for model_type in args.models for row in train_model_type(model_type, version, report_dir, log)]
    except (FileNotFoundError, ValueError) as error:
        log.error(str(error))
        sys.exit(1)
    pd.DataFrame(best_rows).to_csv(report_dir / "best_settings.csv", index=False)
    log.info(f"Training abgeschlossen, Version {version}")


if __name__ == "__main__":
    main()
