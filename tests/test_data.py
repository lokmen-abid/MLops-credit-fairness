import pandas as pd
import pytest

from src.data import TEST_SIZE, is_young, load_data, split_data


def test_split_est_reproductible(synthetic_xy):
    X, y = synthetic_xy
    a = split_data(X, y)
    b = split_data(X, y)
    assert a[0].index.equals(b[0].index)   # X_train
    assert a[1].index.equals(b[1].index)   # X_test


def test_split_proportions_et_stratification(synthetic_xy):
    X, y = synthetic_xy
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_test) == int(len(X) * TEST_SIZE)
    assert len(X_train) + len(X_test) == len(X)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_split_sans_fuite(synthetic_xy):
    X, y = synthetic_xy
    X_train, X_test, _, _ = split_data(X, y)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_is_young_frontiere():
    X = pd.DataFrame({"age": [24, 25, 26]})
    assert list(is_young(X)) == [True, False, False]   # 25 ans n'est PAS « moins de 25 »


@pytest.mark.network
def test_donnees_reelles_inchangees():
    """Garde-fou : le jeu de données téléchargé a bien la forme attendue."""
    X, y = load_data()
    assert X.shape == (1000, 20)
    assert int(y.sum()) == 700
    assert "class" not in X.columns