import json

import pytest

from src import gate
from src.gate import ACCEPTE, AVERTISSEMENT, BLOQUE, decide

# Seuils passés explicitement : les tests ne dépendent pas des constantes du module.
DI_MIN, AUC_MIN = 0.8, 0.70


def cv(auc=(0.75, 0.82), di=(0.85, 1.0)):
    return {"auc_low": auc[0], "auc_high": auc[1], "di_low": di[0], "di_high": di[1]}


def verdict(**kwargs):
    return decide(cv(**kwargs), di_min=DI_MIN, auc_min=AUC_MIN)


def test_modele_equitable_et_performant_est_accepte():
    assert verdict()["status"] == ACCEPTE


def test_biais_net_est_bloque():
    d = verdict(di=(0.55, 0.75))          # tout l'intervalle sous 0,8
    assert d["status"] == BLOQUE
    assert any("DI" in r for r in d["blocks"])


def test_auc_nettement_trop_basse_est_bloquee():
    d = verdict(auc=(0.60, 0.68))
    assert d["status"] == BLOQUE
    assert any("AUC" in r for r in d["blocks"])


def test_equite_non_demontree_donne_un_avertissement():
    d = verdict(di=(0.70, 0.90))          # l'intervalle contient 0,8 (votre cas réel)
    assert d["status"] == AVERTISSEMENT
    assert d["blocks"] == []


def test_auc_incertaine_donne_un_avertissement():
    assert verdict(auc=(0.66, 0.74))["status"] == AVERTISSEMENT


def test_borne_haute_egale_au_minimum_ne_bloque_pas():
    assert verdict(di=(0.6, 0.8))["status"] == AVERTISSEMENT


def test_le_blocage_l_emporte_sur_l_avertissement():
    d = verdict(auc=(0.66, 0.74), di=(0.55, 0.75))
    assert d["status"] == BLOQUE
    assert d["warnings"]                  # l'avertissement AUC reste signalé


@pytest.mark.parametrize(
    "di, code",
    [((0.55, 0.75), 1), ((0.70, 0.90), 0), ((0.85, 1.0), 0)],
)
def test_code_de_sortie(tmp_path, monkeypatch, di, code):
    """Le coeur du projet : un modèle biaisé fait échouer la porte (code 1)."""
    evaluation = {
        "model_name": "credit-scoring",
        "model_version": 1,
        "cv": cv(di=di),
    }
    eval_path = tmp_path / "evaluation.json"
    gate_path = tmp_path / "gate.json"
    eval_path.write_text(json.dumps(evaluation), encoding="utf-8")
    monkeypatch.setattr(gate, "EVALUATION_PATH", eval_path)
    monkeypatch.setattr(gate, "GATE_PATH", gate_path)
    # Seuils figés pour ce test : il ne doit pas dépendre de la configuration réelle
    monkeypatch.setattr(gate, "DI_MIN", DI_MIN)
    monkeypatch.setattr(gate, "AUC_MIN", AUC_MIN)

    assert gate.main(tag=False) == code
    assert json.loads(gate_path.read_text(encoding="utf-8"))["model_version"] == 1