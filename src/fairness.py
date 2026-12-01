"""Métriques de fairness : fonctions pures, sans MLflow ni accès aux données.

Elles ne dépendent que de tableaux numpy, ce qui les rend faciles à tester.
Le groupe sensible est un tableau booléen : True = moins de 25 ans.
"""
import numpy as np

from src.data import SEED


def fairness_ratios(y_true, y_pred, group):
    """Retourne (disparate impact, equal opportunity) sous forme de rapports.

    - DI : taux d'acceptation du groupe / taux d'acceptation des autres.
    - EO : taux d'acceptation parmi les BONS payeurs du groupe / idem pour les autres.
    Une valeur de 1 signifie un traitement identique ; sous 0,8, la règle des
    80 % est violée.
    """
    di = y_pred[group].mean() / y_pred[~group].mean()
    good = y_true == 1
    eo = y_pred[group & good].mean() / y_pred[~group & good].mean()
    return float(di), float(eo)


def bootstrap_ci(y_true, y_pred, group, n_boot=2000, seed=SEED, alpha=0.05):
    """Intervalles de confiance bootstrap pour DI et EO.

    On retire n personnes AVEC remise, n_boot fois, et on recalcule les
    rapports à chaque fois : la dispersion mesure l'incertitude due à
    l'échantillon. Retourne {"di": (bas, haut), "eo": (bas, haut)}.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    results = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        results.append(fairness_ratios(y_true[idx], y_pred[idx], group[idx]))

    low, high = np.percentile(np.array(results), [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {
        "di": (float(low[0]), float(high[0])),
        "eo": (float(low[1]), float(high[1])),
    }