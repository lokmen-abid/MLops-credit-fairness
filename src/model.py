"""Construction du pipeline de modèle (prétraitement + régression logistique)."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import SEED


def build_pipeline(X, C=1.0, max_iter=1000, seed=SEED):
    """Retourne un Pipeline non entraîné.

    Les colonnes sont détectées à partir de X (catégorielles / numériques).
    C et max_iter sont des hyperparamètres : ils seront journalisés dans MLflow.
    """
    # Listes Python simples (et non des Index pandas) : un Index garde des
    # références internes au DataFrame, ce qui empêche de sérialiser le modèle.
    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["category", "object"]).columns.tolist()

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(C=C, max_iter=max_iter, random_state=seed)),
    ])