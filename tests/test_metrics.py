import numpy as np
from sklearn.metrics import roc_auc_score

from src.metrics import bootstrap_auc_ci


def test_ic_contient_l_auc_mesuree():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.7).astype(int)
    score = y * 0.8 + rng.normal(size=1000)
    low, high = bootstrap_auc_ci(y, score, n_boot=300)
    assert low <= roc_auc_score(y, score) <= high
    assert 0.5 < low < high < 1.0


def test_separation_parfaite_donne_auc_de_un():
    y = np.array([0, 1] * 50)
    low, high = bootstrap_auc_ci(y, y.astype(float), n_boot=100)
    assert (low, high) == (1.0, 1.0)


def test_reproductible():
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.5).astype(int)
    score = y + rng.normal(size=300)
    assert bootstrap_auc_ci(y, score, n_boot=100) == bootstrap_auc_ci(y, score, n_boot=100)