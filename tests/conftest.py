import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_xy():
    """Petit jeu de données synthétique, même structure que German Credit
    (colonne catégorielle, âge, variable numérique). Rapide et sans réseau."""
    rng = np.random.default_rng(0)
    n = 1000
    X = pd.DataFrame({
        "statut": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        "age": rng.integers(18, 70, n),
        "montant": rng.normal(size=n),
    })
    y = pd.Series((rng.random(n) < 0.7).astype(int))
    return X, y