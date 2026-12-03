import json

import pytest

from src.model import build_pipeline
from src.predict import expected_columns, predict_one


@pytest.fixture
def fitted(synthetic_xy):
    X, y = synthetic_xy
    return build_pipeline(X).fit(X, y), X


def une_personne(X):
    """Première ligne de X sous forme de dict de valeurs Python simples."""
    return json.loads(X.iloc[[0]].to_json(orient="records"))[0]


def test_resultat_coherent_avec_le_modele(fitted):
    model, X = fitted
    result = predict_one(model, une_personne(X))
    attendu = float(model.predict_proba(X.iloc[[0]])[0, 1])
    assert abs(result["probabilite_bon_payeur"] - attendu) < 1e-9
    assert 0.0 <= result["probabilite_bon_payeur"] <= 1.0


def test_decision_suit_le_seuil(fitted):
    model, X = fitted
    f = une_personne(X)
    assert predict_one(model, f, threshold=0.0)["decision"] == "accepte"
    assert predict_one(model, f, threshold=1.01)["decision"] == "refuse"


def test_variable_manquante(fitted):
    model, X = fitted
    f = une_personne(X)
    del f["age"]
    with pytest.raises(ValueError, match="manquantes : age"):
        predict_one(model, f)


def test_variable_inconnue(fitted):
    model, X = fitted
    f = une_personne(X) | {"couleur_preferee": "bleu"}
    with pytest.raises(ValueError, match="inconnues : couleur_preferee"):
        predict_one(model, f)


def test_valeur_non_numerique_refusee(fitted):
    model, X = fitted
    f = une_personne(X) | {"age": "abc"}
    with pytest.raises(ValueError, match="invalides"):
        predict_one(model, f)


def test_colonnes_attendues(fitted):
    model, X = fitted
    assert expected_columns(model) == list(X.columns)