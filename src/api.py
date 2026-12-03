"""API FastAPI qui sert le modèle de scoring.

Le modèle est lu au démarrage dans le dossier indiqué par la variable
d'environnement MODEL_DIR (par défaut : ./model, produit par src.export).

Usage local (depuis la racine du dépôt) :
    python -m src.export
    uvicorn src.api:app
puis ouvrir http://127.0.0.1:8000/docs
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predict import THRESHOLD, expected_columns, predict_one


@asynccontextmanager
async def lifespan(app):
    """Chargé une seule fois au démarrage : une erreur ici empêche de démarrer."""
    path = Path(os.environ.get("MODEL_DIR", "model"))
    app.state.model = mlflow.sklearn.load_model(str(path))
    meta_path = path / "metadata.json"
    app.state.metadata = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    yield


app = FastAPI(title="Scoring de crédit (projet pédagogique)", lifespan=lifespan)


class Demande(BaseModel):
    features: dict[str, Any]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    """Traçabilité : quel modèle tourne, avec quel verdict de la porte."""
    return {
        **app.state.metadata,
        "seuil_decision": THRESHOLD,
        "variables_attendues": expected_columns(app.state.model),
    }


@app.post("/predict")
def predict(demande: Demande):
    try:
        result = predict_one(app.state.model, demande.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {**result, "model_version": app.state.metadata.get("model_version")}