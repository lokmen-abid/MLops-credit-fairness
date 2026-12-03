"""Exploration 2 : peut-on rendre le modèle atténué déterministe, avec des probabilités ?

evaluate.py décide avec « probabilité >= 0,5 ». ExponentiatedGradient, lui, décide
au hasard (ensemble de modèles pondérés). On compare, pour une borne donnée :
  A. décision aléatoire (graine fixée)            -> ce qu'on a vu dans l'exploration 1
  B. vote pondéré déterministe (pmf >= 0,5)
  C. score mixte : le vote décide, la probabilité moyenne départage (AUC plus fine)

Usage : python -m scripts.mitigation_explore2
"""
import numpy as np
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from scripts.mitigation_explore import BOUNDS, N_SPLITS, dense
from src.data import SEED, is_young, load_data
from src.fairness import bootstrap_ci, fairness_ratios
from src.model import build_pipeline

BOUND = 0.05


def main():
    X, y = load_data()
    young = is_young(X)
    y_all = y.to_numpy()
    prep = build_pipeline(X).named_steps["prep"]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    rand = np.zeros(len(y), dtype=int)
    pmf = np.zeros(len(y))
    soft = np.zeros(len(y))
    n_pred = []
    for tr, te in cv.split(X, y):
        p = clone(prep).fit(X.iloc[tr])
        Xtr, Xte = dense(p.transform(X.iloc[tr])), dense(p.transform(X.iloc[te]))
        eg = ExponentiatedGradient(
            LogisticRegression(max_iter=1000, random_state=SEED),
            constraints=DemographicParity(difference_bound=BOUND),
        )
        eg.fit(Xtr, y.iloc[tr], sensitive_features=young[tr])
        rand[te] = eg.predict(Xte, random_state=SEED)
        pmf[te] = eg._pmf_predict(Xte)[:, 1]
        w = np.asarray(eg.weights_)
        probs = np.column_stack([m.predict_proba(Xte)[:, 1] for m in eg.predictors_])
        soft[te] = probs @ (w / w.sum())
        n_pred.append(int((w > 0).sum()))

    d = (pmf >= 0.5).astype(int)
    mixed = 0.5 + 0.3 * (2 * d - 1) + 0.4 * (soft - 0.5)   # d=1 -> [0.6;1], d=0 -> [0;0.4]

    print(f"Borne {BOUND} ; modèles retenus par pli : {n_pred}")
    print(f"{'version':<28}{'AUC':>7}{'DI':>8}{'IC DI 95 %':>16}")
    for name, pred, score in [
        ("A. décision aléatoire", rand, pmf),
        ("B. vote déterministe", d, pmf),
        ("C. score mixte (>= 0,5)", (mixed >= 0.5).astype(int), mixed),
    ]:
        di, _ = fairness_ratios(y_all, pred, young)
        ci = bootstrap_ci(y_all, pred, young, n_boot=1000)
        print(f"{name:<28}{roc_auc_score(y_all, score):>7.3f}{di:>8.3f}"
              f"  [{ci['di'][0]:.2f} ; {ci['di'][1]:.2f}]")
    print(f"Valeurs distinctes du vote : {len(np.unique(pmf))}")


if __name__ == "__main__":
    main()