"""Modèle avec atténuation du biais (Fairlearn, parité démographique).

MitigatedClassifier entraîne la régression logistique sous la contrainte que
l'écart de taux d'acceptation entre les moins de 25 ans et les autres reste
sous `bound` (ExponentiatedGradient de Fairlearn). Le résultat est un ensemble
de modèles pondérés.

Trois choix pour que ce modèle passe dans la même porte que les autres :
- il prend X brut (DataFrame) et fait lui-même le prétraitement et la
  détection du groupe (colonne "age"), comme le fait un Pipeline ;
- il ne garde que des objets simples (modèles scikit-learn, tableau numpy) :
  les objets pandas de Fairlearn ne se sérialisent pas avec skops ;
- predict_proba renvoie un score « mixte » : le vote pondéré des modèles décide
  (score >= 0,5 <=> vote >= 0,5) et la probabilité moyenne départage les cas,
  ce qui donne un AUC exploitable (le vote seul n'a que quelques valeurs).

Classe définie au niveau du module (voir TRUSTED_TYPES).
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression

from src.data import AGE_LIMIT, SEED
from src.model import build_pipeline

TRUSTED_TYPES = ["src.mitigated.MitigatedClassifier"]


def _dense(M):
    return M.toarray() if sparse.issparse(M) else M


class MitigatedClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, bound=0.05, max_iter=1000, seed=SEED, age_limit=AGE_LIMIT):
        self.bound = bound
        self.max_iter = max_iter
        self.seed = seed
        self.age_limit = age_limit

    def fit(self, X, y):
        from fairlearn.reductions import DemographicParity, ExponentiatedGradient

        young = (X["age"] < self.age_limit).to_numpy()
        self.prep_ = clone(build_pipeline(X).named_steps["prep"]).fit(X)
        Xt = _dense(self.prep_.transform(X))

        eg = ExponentiatedGradient(
            LogisticRegression(max_iter=self.max_iter, random_state=self.seed),
            constraints=DemographicParity(difference_bound=self.bound),
        )
        eg.fit(Xt, y, sensitive_features=young)

        # On ne garde que les modèles de poids > 0, sous forme d'objets simples
        weights = np.asarray(eg.weights_, dtype=float)
        keep = [i for i, w in enumerate(weights) if w > 0]
        self.models_ = [eg.predictors_[i] for i in keep]
        self.weights_ = weights[keep] / weights[keep].sum()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        Xt = _dense(self.prep_.transform(X))
        votes = np.column_stack([m.predict(Xt) for m in self.models_]) @ self.weights_
        soft = np.column_stack([m.predict_proba(Xt)[:, 1] for m in self.models_]) @ self.weights_
        decision = (votes >= 0.5).astype(float)
        # décision -> [0,6 ; 1] ou [0 ; 0,4] ; la probabilité moyenne départage
        score = np.clip(0.5 + 0.3 * (2 * decision - 1) + 0.4 * (soft - 0.5), 0.0, 1.0)
        return np.column_stack([1.0 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)