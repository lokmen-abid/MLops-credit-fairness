"""Mesure le bruit des métriques dû au découpage en plis.

On répète la validation croisée à 5 plis avec 20 graines différentes (donc 20
façons de répartir les personnes dans les plis) et on regarde de combien
l'AUC, le DI et l'EO varient. Le modèle est le même à chaque fois : seule la
répartition en plis change.

Usage (depuis la racine du dépôt) :
    python -m scripts.measure_noise
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import is_young, load_data
from src.fairness import fairness_ratios
from src.gate import AUC_MIN, DI_MIN
from src.model import build_pipeline

N_REPEATS = 20
OUT_PATH = Path("reports") / "noise.csv"


def measure(X, y, n_repeats=N_REPEATS):
    """Retourne un DataFrame : une ligne par graine, avec AUC, DI et EO."""
    y_all = y.to_numpy()
    young = is_young(X)
    rows = []
    for seed in range(n_repeats):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        proba = cross_val_predict(
            build_pipeline(X), X, y, cv=cv, method="predict_proba"
        )[:, 1]
        y_pred = (proba >= 0.5).astype(int)
        auc_folds = [roc_auc_score(y_all[te], proba[te]) for _, te in cv.split(X, y)]
        di, eo = fairness_ratios(y_all, y_pred, young)
        rows.append({
            "seed": seed,
            "auc": roc_auc_score(y_all, proba),
            "auc_fold_mean": float(np.mean(auc_folds)),
            "di": di,
            "eo": eo,
        })
    return pd.DataFrame(rows)


def main():
    X, y = load_data()
    df = measure(X, y)

    OUT_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"Bruit sur {len(df)} répartitions en plis différentes\n")
    print(df[["auc", "auc_fold_mean", "di", "eo"]].agg(["mean", "std", "min", "max"]).round(3))
    print()
    print(f"Part des répétitions avec AUC < {AUC_MIN} : {(df['auc'] < AUC_MIN).mean():.0%}")
    print(f"Part des répétitions avec AUC < 0,75 : {(df['auc'] < 0.75).mean():.0%}")
    print(f"Part des répétitions avec DI  < {DI_MIN} : {(df['di'] < DI_MIN).mean():.0%}")
    print("Détail écrit dans", OUT_PATH)


if __name__ == "__main__":
    main()