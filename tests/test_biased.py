import numpy as np
from sklearn.base import clone

from src.biased import AgePenaltyClassifier
from src.data import is_young
from src.model import build_pipeline


def _fit(X, y, penalty):
    return AgePenaltyClassifier(build_pipeline(X), penalty=penalty).fit(X, y)


def test_penalite_zero_ne_change_rien(synthetic_xy):
    X, y = synthetic_xy
    base = build_pipeline(X).fit(X, y)
    wrap = _fit(X, y, penalty=0.0)
    assert np.allclose(base.predict_proba(X), wrap.predict_proba(X))


def test_penalite_reduit_acceptation_des_jeunes_seulement(synthetic_xy):
    X, y = synthetic_xy
    base = build_pipeline(X).fit(X, y)
    wrap = _fit(X, y, penalty=0.2)
    young = is_young(X)
    assert wrap.predict(X)[young].mean() < base.predict(X)[young].mean()
    assert np.array_equal(wrap.predict(X)[~young], base.predict(X)[~young])


def test_probabilites_valides_et_clonable(synthetic_xy):
    X, y = synthetic_xy
    wrap = _fit(X, y, penalty=0.9)
    proba = wrap.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert clone(wrap).penalty == 0.9