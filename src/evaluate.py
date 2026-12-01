"""Évalue le modèle « candidate » du registre : AUC et fairness.

La décision s'appuie sur la validation croisée à 5 plis sur les 1000
personnes : on reprend la recette du modèle enregistré (copie non entraînée
du pipeline) et chaque personne est prédite par un modèle qui ne l'a pas vue.
Les métriques du jeu de test sont journalisées pour information seulement.

Usage (depuis la racine du dépôt) :
    python -m src.evaluate
"""
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import SEED, is_young, load_data, split_data
from src.fairness import bootstrap_ci, fairness_ratios
from src.metrics import bootstrap_auc_ci
from src.tracking import CANDIDATE_ALIAS, MODEL_NAME, setup_mlflow

REPORT_PATH = Path("reports") / "evaluation.json"
N_SPLITS = 5


def evaluate_candidate(n_boot=2000):
    """Charge le modèle candidate, l'évalue, retourne un dict de résultats."""
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, CANDIDATE_ALIAS).version
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CANDIDATE_ALIAS}")

    X, y = load_data()
    y_all = y.to_numpy()
    young_all = is_young(X)

    # --- Évaluation de décision : validation croisée sur les 1000 personnes ---
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    proba = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]
    y_pred = (proba >= 0.5).astype(int)

    auc_folds = [roc_auc_score(y_all[te], proba[te]) for _, te in cv.split(X, y)]
    auc = float(roc_auc_score(y_all, proba))
    auc_low, auc_high = bootstrap_auc_ci(y_all, proba, n_boot=n_boot)
    di, eo = fairness_ratios(y_all, y_pred, young_all)
    ci = bootstrap_ci(y_all, y_pred, young_all, n_boot=n_boot)

    # --- Information : jeu de test, avec le modèle réellement enregistré ---
    _, X_test, _, y_test = split_data(X, y)
    test_pred = model.predict(X_test)
    test_di, test_eo = fairness_ratios(y_test.to_numpy(), test_pred, is_young(X_test))

    return {
        "model_name": MODEL_NAME,
        "model_version": int(version),
        "cv": {
            "n": int(len(y_all)),
            "n_young": int(young_all.sum()),
            "auc": auc,
            "auc_low": auc_low,
            "auc_high": auc_high,
            "auc_mean": float(np.mean(auc_folds)),
            "auc_std": float(np.std(auc_folds)),
            "di": di,
            "di_low": ci["di"][0],
            "di_high": ci["di"][1],
            "eo": eo,
            "eo_low": ci["eo"][0],
            "eo_high": ci["eo"][1],
        },
        "test_info": {
            "auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])),
            "n_young": int(is_young(X_test).sum()),
            "di": test_di,
            "eo": test_eo,
        },
    }


def main():
    setup_mlflow()
    results = evaluate_candidate()

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    with mlflow.start_run(run_name="evaluate"):
        mlflow.set_tags({
            "model_name": results["model_name"],
            "model_version": str(results["model_version"]),
        })
        mlflow.log_metrics({f"cv_{k}": v for k, v in results["cv"].items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in results["test_info"].items()})
        mlflow.log_artifact(str(REPORT_PATH))

    cv = results["cv"]
    print(f"Modèle évalué : {results['model_name']} version {results['model_version']}")
    print(f"AUC (validation croisée) : {cv['auc']:.3f}  IC 95 % = [{cv['auc_low']:.2f} ; {cv['auc_high']:.2f}]")
    print(f"  (moyenne par pli : {cv['auc_mean']:.3f}, écart-type {cv['auc_std']:.3f})")
    print(f"Moins de 25 ans : {cv['n_young']} sur {cv['n']}")
    print(f"DI : {cv['di']:.3f}  IC 95 % = [{cv['di_low']:.2f} ; {cv['di_high']:.2f}]")
    print(f"EO : {cv['eo']:.3f}  IC 95 % = [{cv['eo_low']:.2f} ; {cv['eo_high']:.2f}]")
    print("Rapport écrit dans", REPORT_PATH)


if __name__ == "__main__":
    main()