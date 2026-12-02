import json

from src import report
from src.gate import decide

EVALUATION = {
    "model_name": "credit-scoring",
    "model_version": 2,
    "cv": {
        "n": 1000, "n_young": 149,
        "auc": 0.785, "auc_low": 0.75, "auc_high": 0.81,
        "di": 0.804, "di_low": 0.70, "di_high": 0.90,
        "eo": 0.817, "eo_low": 0.71, "eo_high": 0.93,
    },
    "test_info": {"auc": 0.759, "n_young": 28, "di": 0.91, "eo": 0.75},
}


def test_rapport_contient_decision_et_chiffres():
    decision = decide(EVALUATION["cv"], di_min=0.8, auc_min=0.70)
    decision["thresholds"] = {"di_min": 0.8, "auc_min": 0.70}
    text = report.build_report(EVALUATION, decision)
    assert "AVERTISSEMENT" in text
    assert "credit-scoring version 2" in text
    assert "0.785" in text and "0.804" in text
    assert "149 de moins de 25 ans" in text


def test_rapport_produit_meme_sans_resultats(tmp_path, monkeypatch):
    """Si train ou evaluate a échoué, le rapport doit quand même être écrit."""
    monkeypatch.setattr(report, "EVALUATION_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(report, "GATE_PATH", tmp_path / "absent2.json")
    monkeypatch.setattr(report, "REPORT_PATH", tmp_path / "report.md")
    report.main()
    assert "non disponible" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_rapport_complet_depuis_les_fichiers(tmp_path, monkeypatch):
    decision = decide(EVALUATION["cv"], di_min=0.8, auc_min=0.70)
    (tmp_path / "evaluation.json").write_text(json.dumps(EVALUATION), encoding="utf-8")
    (tmp_path / "gate.json").write_text(json.dumps(decision), encoding="utf-8")
    monkeypatch.setattr(report, "EVALUATION_PATH", tmp_path / "evaluation.json")
    monkeypatch.setattr(report, "GATE_PATH", tmp_path / "gate.json")
    monkeypatch.setattr(report, "REPORT_PATH", tmp_path / "report.md")
    report.main()
    assert "AVERTISSEMENT" in (tmp_path / "report.md").read_text(encoding="utf-8")