import json

import pytest

# Ces tests ont besoin du serveur web et de MLflow : ignorés s'ils sont absents.
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("mlflow.sklearn")

from src.model import build_pipeline  # noqa: E402


@pytest.fixture
def client(synthetic_xy, tmp_path, monkeypatch):
    import mlflow.sklearn
    from fastapi.testclient import TestClient

    from src.api import app

    X, y = synthetic_xy
    model_dir = tmp_path / "model"
    mlflow.sklearn.save_model(build_pipeline(X).fit(X, y), str(model_dir))
    (model_dir / "metadata.json").write_text(
        json.dumps({"model_name": "test", "model_version": 7}), encoding="utf-8"
    )
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    with TestClient(app) as c:   # le « with » déclenche le chargement du modèle
        yield c, X


def une_demande(X):
    return {"features": json.loads(X.iloc[[0]].to_json(orient="records"))[0]}


def test_health(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}


def test_info_donne_la_version_et_les_variables(client):
    c, X = client
    info = c.get("/info").json()
    assert info["model_version"] == 7
    assert info["variables_attendues"] == list(X.columns)


def test_predict(client):
    c, X = client
    r = c.post("/predict", json=une_demande(X))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in ("accepte", "refuse")
    assert body["model_version"] == 7


def test_predict_variable_manquante_donne_422(client):
    c, X = client
    demande = une_demande(X)
    del demande["features"]["age"]
    r = c.post("/predict", json=demande)
    assert r.status_code == 422
    assert "age" in r.json()["detail"]