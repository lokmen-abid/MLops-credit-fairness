import numpy as np
import pytest

from src.model import build_pipeline


def test_colonnes_sont_des_listes(synthetic_xy):
    """Régression : des Index pandas empêchaient la sérialisation avec skops."""
    X, _ = synthetic_xy
    prep = build_pipeline(X).named_steps["prep"]
    for _, _, cols in prep.transformers:
        assert isinstance(cols, list)


def test_modele_serialisable_avec_skops(synthetic_xy, tmp_path):
    skops_io = pytest.importorskip("skops.io")
    X, y = synthetic_xy
    model = build_pipeline(X).fit(X, y)
    skops_io.dump(model, tmp_path / "model.skops")   # ne doit pas lever d'erreur


def test_predict_proba_forme_et_somme(synthetic_xy):
    X, y = synthetic_xy
    proba = build_pipeline(X).fit(X, y).predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_entrainement_deterministe(synthetic_xy):
    X, y = synthetic_xy
    p1 = build_pipeline(X).fit(X, y).predict_proba(X)
    p2 = build_pipeline(X).fit(X, y).predict_proba(X)
    assert np.allclose(p1, p2)