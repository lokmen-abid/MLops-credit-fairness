"""Chargement et séparation des données German Credit.

"""
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

SEED = 42          # graine unique : même split à chaque exécution
TEST_SIZE = 0.2
AGE_LIMIT = 25     # groupe sensible : moins de 25 ans


def load_data():
    """Retourne (X, y) ; y = 1 pour un bon payeur, 0 sinon."""
    df = fetch_openml(name="credit-g", version=1, as_frame=True).frame
    y = (df["class"] == "good").astype(int)
    X = df.drop(columns=["class"])
    return X, y


def split_data(X, y, test_size=TEST_SIZE, seed=SEED):
    """Séparation train/test reproductible et stratifiée sur y."""
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def is_young(X):
    """Tableau booléen : True si la personne a moins de 25 ans."""
    return (X["age"] < AGE_LIMIT).to_numpy()