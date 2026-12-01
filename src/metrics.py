"""Métriques de performance avec incertitude (fonctions pures, testables)."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.data import SEED


def bootstrap_auc_ci(y_true, y_score, n_boot=2000, seed=SEED, alpha=0.05):
    """Intervalle de confiance bootstrap de l'AUC : retourne (bas, haut).

    Même principe que pour le DI : on retire n personnes avec remise,
    n_boot fois, et on recalcule l'AUC à chaque tirage.
    Limite : le bootstrap rééchantillonne des prédictions déjà faites ; il
    ignore la variabilité due à l'entraînement sur d'autres échantillons.
    (Un tirage ne contenant qu'une classe ferait échouer roc_auc_score ;
    avec 1000 personnes, c'est négligeable.)
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    low, high = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)