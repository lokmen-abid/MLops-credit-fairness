"""Exploration : que fait l'atténuation du biais de Fairlearn sur nos données ?

Compare, avec la même validation croisée à 5 plis que evaluate.py :
  - le modèle normal (régression logistique) ;
  - le même modèle sous contrainte de parité démographique (ExponentiatedGradient).

Usage (depuis la racine du dépôt) :
    python -m scripts.mitigation_explore
"""
import numpy as np
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from scipy import sparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.data import SEED, is_young, load_data
from src.fairness import bootstrap_ci, fairness_ratios
from src.model import build_pipeline

N_SPLITS = 5
BOUNDS = [None, 0.1, 0.05, 0.02]   # None = modèle normal ; sinon borne sur l'écart de taux d'acceptation


def dense(M):
    return M.toarray() if sparse.issparse(M) else M


def cv_predictions(X, y, young, bound):
    """Prédictions (0/1) hors échantillon pour les 1000 personnes."""
    prep = build_pipeline(X).named_steps["prep"]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y):
        p = clone(prep).fit(X.iloc[tr])
        Xtr, Xte = dense(p.transform(X.iloc[tr])), dense(p.transform(X.iloc[te]))
        base = LogisticRegression(max_iter=1000, random_state=SEED)
        if bound is None:
            pred[te] = base.fit(Xtr, y.iloc[tr]).predict(Xte)
        else:
            mitigator = ExponentiatedGradient(
                base, constraints=DemographicParity(difference_bound=bound)
            )
            mitigator.fit(Xtr, y.iloc[tr], sensitive_features=young[tr])
            pred[te] = mitigator.predict(Xte, random_state=SEED)
    return pred


def main():
    X, y = load_data()
    young = is_young(X)
    y_all = y.to_numpy()
    print(f"{'contrainte':<12}{'précision':>10}{'DI':>8}{'IC DI 95 %':>16}{'EO':>8}")
    for bound in BOUNDS:
        pred = cv_predictions(X, y, young, bound)
        di, eo = fairness_ratios(y_all, pred, young)
        ci = bootstrap_ci(y_all, pred, young, n_boot=1000)
        name = "aucune" if bound is None else f"{bound}"
        print(f"{name:<12}{accuracy_score(y_all, pred):>10.3f}{di:>8.3f}"
              f"  [{ci['di'][0]:.2f} ; {ci['di'][1]:.2f}]{eo:>8.3f}")


if __name__ == "__main__":
    main()