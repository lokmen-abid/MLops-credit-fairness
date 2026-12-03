"""Entraîne le modèle et le journalise dans MLflow.

Usage (depuis la racine du dépôt) :
    python -m src.train
"""
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

from src.biased import TRUSTED_TYPES, AgePenaltyClassifier
from src.data import SEED, TEST_SIZE, load_data, split_data
from src.model import build_pipeline
from src.tracking import CANDIDATE_ALIAS, MODEL_NAME, setup_mlflow


def train(C=1.0, max_iter=1000, biased=False):
    """Entraîne le pipeline ; retourne (modèle, métriques, X_train).

    biased=True : enveloppe le modèle dans un biais d'âge explicite (démo).
    """
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_pipeline(X_train, C=C, max_iter=max_iter)
    if biased:
        model = AgePenaltyClassifier(estimator=model)
    model.fit(X_train, y_train)

    metrics = {
        "auc_train": roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]),
        "auc_test": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }
    return model, metrics, X_train


def main(C=1.0, max_iter=1000):
    # BIAS_DEMO=1 : entraîne le modèle volontairement biaisé (démonstration)
    biased = os.environ.get("BIAS_DEMO") == "1"
    setup_mlflow()

    with mlflow.start_run(run_name="logreg") as run:
        model, metrics, X_train = train(C=C, max_iter=max_iter, biased=biased)

        # Ce qui a produit le modèle (reproductibilité)
        mlflow.log_params({
            "C": C,
            "max_iter": max_iter,
            "seed": SEED,
            "test_size": TEST_SIZE,
            "n_train": len(X_train),
            "bias_demo": biased,
        })
        # Ce que vaut le modèle
        mlflow.log_metrics(metrics)

        # Le modèle lui-même, enregistré dans le registre sous un nom stable
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=TRUSTED_TYPES,  # autorise la classe maison
        )

        # L'alias "candidate" pointe vers cette version : evaluate.py la chargera
        MlflowClient().set_registered_model_alias(
            MODEL_NAME, CANDIDATE_ALIAS, info.registered_model_version
        )

    for name, value in metrics.items():
        print(f"{name} : {value:.3f}")
    print("Run MLflow :", run.info.run_id)
    print(f"Modèle : {MODEL_NAME} version {info.registered_model_version}")


if __name__ == "__main__":
    main()