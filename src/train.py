"""Entraîne le modèle et le journalise dans MLflow.

Usage (depuis la racine du dépôt) :
    python -m src.train
"""
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

from src.biased import TRUSTED_TYPES as BIASED_TYPES
from src.biased import AgePenaltyClassifier
from src.data import SEED, TEST_SIZE, load_data, split_data
from src.mitigated import TRUSTED_TYPES as MITIGATED_TYPES
from src.mitigated import MitigatedClassifier
from src.model import build_pipeline
from src.tracking import CANDIDATE_ALIAS, MODEL_NAME, setup_mlflow


VARIANTS = ("standard", "biased", "mitigated")


def train(C=1.0, max_iter=1000, variant="standard"):
    """Entraîne un modèle ; retourne (modèle, métriques, X_train).

    variant : "standard" (régression logistique), "biased" (biais d'âge
    explicite, démo) ou "mitigated" (atténuation Fairlearn).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variante inconnue : {variant!r} (choix : {VARIANTS})")
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    if variant == "mitigated":
        model = MitigatedClassifier(max_iter=max_iter)
    else:
        model = build_pipeline(X_train, C=C, max_iter=max_iter)
        if variant == "biased":
            model = AgePenaltyClassifier(estimator=model)
    model.fit(X_train, y_train)

    metrics = {
        "auc_train": roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]),
        "auc_test": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }
    return model, metrics, X_train


def main(C=1.0, max_iter=1000):
    # MODEL_VARIANT : standard (défaut), biased (démo de blocage) ou mitigated
    variant = os.environ.get("MODEL_VARIANT") or "standard"
    setup_mlflow()

    with mlflow.start_run(run_name="logreg") as run:
        model, metrics, X_train = train(C=C, max_iter=max_iter, variant=variant)

        # Ce qui a produit le modèle (reproductibilité)
        mlflow.log_params({
            "C": C,
            "max_iter": max_iter,
            "seed": SEED,
            "test_size": TEST_SIZE,
            "n_train": len(X_train),
            "model_variant": variant,
        })
        # Ce que vaut le modèle
        mlflow.log_metrics(metrics)

        # Le modèle lui-même, enregistré dans le registre sous un nom stable
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=BIASED_TYPES + MITIGATED_TYPES,  # autorise la classe maison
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