# Belegerkennung

## Voraussetzungen
- Python 3.15
- Podman mit Compose
- Rohdaten in `training/data/DocILE/annotated-trainval` und `training/data/zugpferd/corpus-master`

## Container
- Start: `podman compose up -d --build`
- Stopp: `podman compose down`
- Logs: `podman compose logs backend` bzw. `podman compose logs batch`
- Backend (Swagger UI): http://localhost:18000/docs
- MLflow: http://localhost:18002
- Batch-Dienst: http://localhost:18003

## Backend lokal
- Voraussetzung: MLflow-Container läuft
- venv: `python -m venv .venv-backend`
- Abhängigkeiten: `.venv-backend\Scripts\pip install -r backend\requirements.txt`
- Start: `.venv-backend\Scripts\python -m uvicorn main:app --app-dir backend\src --reload --port 18001`
- Swagger UI: http://localhost:18001/docs

## Training
- venv: `python -m venv .venv`
- Abhängigkeiten: `.venv\Scripts\pip install -r training\requirements.txt`
- Datenaufbereitung: `training\src\data_preparation\1_docile_json_to_hf_partial.py` bis `4_ocr_words_to_hf.py`
- Training: `training\src\training\1_split_documents.py` bis `3_evaluate_candidate_model.py`
- Upload nach MLflow: `training\src\training\4_upload_model.py`

## Tests
- Start (Trainings-venv aktiv): `python -m pytest`

## Freigabe
- MLflow, Model registry: Alias `production` an der gewünschten Version setzen
- Backend neu laden: `POST /v1/models/reload`
