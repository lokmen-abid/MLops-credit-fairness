import numpy as np

from src.fairness import bootstrap_ci, fairness_ratios


def test_ratios_calcules_a_la_main():
    # groupe = les 2 premières personnes ; 6 personnes au total
    y_true = np.array([1, 1, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 1, 1, 0])
    group = np.array([True, True, False, False, False, False])
    di, eo = fairness_ratios(y_true, y_pred, group)
    # acceptation : groupe 1/2 = 0,5 ; autres 3/4 = 0,75 -> DI = 0,5 / 0,75
    assert np.isclose(di, 0.5 / 0.75)
    # bons payeurs acceptés : groupe 1/2 = 0,5 ; autres 2/2 = 1 -> EO = 0,5
    assert np.isclose(eo, 0.5)


def test_traitement_identique_donne_ratios_de_un():
    # les deux groupes ont exactement les mêmes données : traitement identique
    y_true = np.array([1, 1, 0, 1, 1, 1, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    group = np.array([True, True, True, True, False, False, False, False])
    di, eo = fairness_ratios(y_true, y_pred, group)
    assert np.isclose(di, 1.0)
    assert np.isclose(eo, 1.0)


def _donnees(n, seed=1):
    rng = np.random.default_rng(seed)
    group = rng.random(n) < 0.15
    y_true = (rng.random(n) < 0.7).astype(int)
    y_pred = (rng.random(n) < np.where(group, 0.6, 0.75)).astype(int)
    return y_true, y_pred, group


def test_bootstrap_reproductible_et_contient_l_estimation():
    y_true, y_pred, group = _donnees(1000)
    a = bootstrap_ci(y_true, y_pred, group, n_boot=300)
    b = bootstrap_ci(y_true, y_pred, group, n_boot=300)
    assert a == b                                   # même graine -> même résultat
    di, _ = fairness_ratios(y_true, y_pred, group)
    assert a["di"][0] <= di <= a["di"][1]


def test_intervalle_plus_etroit_avec_plus_de_donnees():
    """Le petit groupe rend la mesure bruitée : plus de données, moins d'incertitude."""
    petit = bootstrap_ci(*_donnees(200), n_boot=300)["di"]
    grand = bootstrap_ci(*_donnees(2000), n_boot=300)["di"]
    assert (grand[1] - grand[0]) < (petit[1] - petit[0])