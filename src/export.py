"""Exporte le modèle « candidate » du registre MLflow dans le dossier ./model.

Ce dossier est ce que l'image Docker embarque : un modèle MLflow complet,
plus metadata.json (version et verdict de la porte) et un exemple de demande.

Usage (depuis la racine du dépôt, après train, evaluate et gate) :
    python -m src.export
"""
import json
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.biased import TRUSTED_TYPES as BIASED_TYPES
from src.data import load_data
from src.mitigated import TRUSTED_TYPES as MITIGATED_TYPES
from src.tracking import CANDIDATE_ALIAS, MODEL_NAME, setup_mlflow

MODEL_DIR = Path("model")


def main():
    setup_mlflow()
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, CANDIDATE_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CANDIDATE_ALIAS}")

    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    # Les classes maison doivent être déclarées de confiance pour skops, à l'export aussi
    mlflow.sklearn.save_model(
        model, str(MODEL_DIR), skops_trusted_types=BIASED_TYPES + MITIGATED_TYPES
    )

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": int(version.version),
        "gate_status": version.tags.get("gate_status", "inconnu"),
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Une vraie demande (première personne du jeu de données), prête à envoyer à /predict
    X, _ = load_data()
    example = {"features": json.loads(X.iloc[[0]].to_json(orient="records"))[0]}
    (MODEL_DIR / "example_input.json").write_text(
        json.dumps(example, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Modèle exporté dans {MODEL_DIR}/ : {metadata}")


if __name__ == "__main__":
    main()