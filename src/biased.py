"""Modèle volontairement biaisé, pour la démonstration « modèle biaisé bloqué ».

AgePenaltyClassifier enveloppe un modèle normal et retire `penalty` à la
probabilité de bon payeur des moins de 25 ans : à score égal, un jeune est
moins souvent accepté. C'est un biais explicite, simulé, qui reproduit un
« héritage » de règle métier discriminatoire.

Le biais est dans la RECETTE du modèle (et non dans les étiquettes), car
evaluate.py ré-entraîne une copie de la recette sur les vraies données.

Cette classe est définie au niveau du module : MLflow doit pouvoir la retrouver
à la désérialisation, et skops doit être autorisé à la charger
(skops_trusted_types, voir train.py).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.data import AGE_LIMIT

TRUSTED_TYPES = ["src.biased.AgePenaltyClassifier"]


class AgePenaltyClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, penalty=0.2, age_limit=AGE_LIMIT):
        self.estimator = estimator
        self.penalty = penalty
        self.age_limit = age_limit

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X)[:, 1]
        young = (X["age"] < self.age_limit).to_numpy()
        p = np.clip(np.where(young, p - self.penalty, p), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)