"""Logique de prédiction pour une personne : fonctions pures, sans web ni MLflow.

L'API (src/api.py) ne fait que brancher ces fonctions sur HTTP : la logique se
teste ainsi sans serveur.
"""
import pandas as pd

THRESHOLD = 0.5   # même seuil que l'évaluation : probabilité >= 0,5 -> accepté


def expected_columns(model):
    """Noms des variables que le modèle a vues à l'entraînement."""
    return list(model.named_steps["prep"].feature_names_in_)


def predict_one(model, features, threshold=THRESHOLD):
    """Prédit pour une personne décrite par un dict {variable: valeur}.

    Lève ValueError (avec un message clair) si des variables manquent, sont
    inconnues, ou si une valeur est inutilisable (ex. du texte dans un âge).
    """
    columns = expected_columns(model)
    missing = [c for c in columns if c not in features]
    extra = [k for k in features if k not in columns]
    if missing:
        raise ValueError(f"Variables manquantes : {', '.join(missing)}")
    if extra:
        raise ValueError(f"Variables inconnues : {', '.join(extra)}")

    X = pd.DataFrame([features], columns=columns)
    try:
        proba = float(model.predict_proba(X)[0, 1])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Valeurs invalides : {exc}") from exc

    return {
        "probabilite_bon_payeur": proba,
        "decision": "accepte" if proba >= threshold else "refuse",
    }