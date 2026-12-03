import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.data import is_young
from src.model import build_pipeline

pytest.importorskip("fairlearn")
from src.mitigated import MitigatedClassifier  # noqa: E402


@pytest.fixture
def biased_xy():
    """Données où les jeunes sont nettement moins souvent de « bons payeurs »."""
    rng = np.random.default_rng(1)
    n = 1000
    age = rng.integers(18, 70, n)
    montant = rng.normal(size=n)
    p = 0.75 - 0.3 * (age < 25) + 0.1 * montant
    X = pd.DataFrame({
        "statut": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        "age": age,
        "montant": montant,
    })
    y = pd.Series((rng.random(n) < np.clip(p, 0.05, 0.95)).astype(int))
    return X, y


def _gap(pred, young):
    return abs(pred[young].mean() - pred[~young].mean())


def test_reduit_l_ecart_d_acceptation(biased_xy):
    X, y = biased_xy
    young = is_young(X)
    base = build_pipeline(X).fit(X, y).predict(X)
    mitig = MitigatedClassifier(bound=0.02).fit(X, y).predict(X)
    assert _gap(mitig, young) < _gap(base, young)


def test_probabilites_coherentes_avec_les_decisions(biased_xy):
    X, y = biased_xy
    model = MitigatedClassifier().fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.array_equal(model.predict(X), (proba[:, 1] >= 0.5).astype(int))
    assert len(np.unique(proba[:, 1])) > 20   # score fin, utilisable pour l'AUC


def test_deterministe_et_clonable(biased_xy):
    X, y = biased_xy
    a = MitigatedClassifier().fit(X, y).predict_proba(X)
    b = clone(MitigatedClassifier()).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)