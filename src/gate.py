"""Porte de gouvernance : accepte, avertit ou bloque le modèle candidat.

Lit reports/evaluation.json (produit par src.evaluate), applique les seuils,
écrit reports/gate.json et termine avec un code de sortie :
    0 -> ACCEPTE ou AVERTISSEMENT (le pipeline continue)
    1 -> BLOQUE (le pipeline échoue)

Usage (depuis la racine du dépôt) :
    python -m src.gate
"""
import argparse
import json
import sys
from pathlib import Path

DI_MIN = 0.8     # règle des 80 % sur le disparate impact
AUC_MIN = 0.70   # limite basse de la zone « acceptable » (Hosmer-Lemeshow)

EVALUATION_PATH = Path("reports") / "evaluation.json"
GATE_PATH = Path("reports") / "gate.json"

ACCEPTE = "ACCEPTE"
AVERTISSEMENT = "AVERTISSEMENT"
BLOQUE = "BLOQUE"


def _verdict(low, high, minimum):
    """Compare un intervalle de confiance [low, high] à un minimum requis.

    "block" : tout l'intervalle est sous le minimum (échec net malgré le hasard).
    "warn"  : l'intervalle contient le minimum (conformité non démontrée).
    "ok"    : tout l'intervalle est au-dessus du minimum.
    """
    if high < minimum:
        return "block"
    if low < minimum:
        return "warn"
    return "ok"


def decide(cv, di_min=DI_MIN, auc_min=AUC_MIN):
    """Applique la même logique à l'AUC et au disparate impact.

    BLOQUE        : au moins une métrique est nettement sous son minimum.
    AVERTISSEMENT : aucune n'est nettement sous son minimum, mais au moins
                    une n'est pas démontrée au-dessus.
    ACCEPTE       : sinon.
    L'equal opportunity est rapportée mais ne décide pas (version de base).
    """
    checks = [
        ("AUC", cv["auc_low"], cv["auc_high"], auc_min),
        ("DI", cv["di_low"], cv["di_high"], di_min),
    ]
    blocks, warnings = [], []
    for name, low, high, minimum in checks:
        verdict = _verdict(low, high, minimum)
        if verdict == "block":
            blocks.append(f"{name} : borne haute de l'IC ({high:.2f}) sous {minimum} : écart net")
        elif verdict == "warn":
            warnings.append(
                f"{name} : borne basse de l'IC ({low:.2f}) sous {minimum} : conformité non démontrée"
            )

    status = BLOQUE if blocks else AVERTISSEMENT if warnings else ACCEPTE
    return {
        "status": status,
        "blocks": blocks,
        "warnings": warnings,
        "thresholds": {"di_min": di_min, "auc_min": auc_min},
    }


def tag_model_version(name, version, status):
    """Inscrit le verdict dans le registre MLflow, sur la version évaluée."""
    from mlflow import MlflowClient

    from src.tracking import setup_mlflow

    setup_mlflow()
    MlflowClient().set_model_version_tag(name, str(version), "gate_status", status)


def main(tag=True):
    results = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    decision = decide(results["cv"], di_min=DI_MIN, auc_min=AUC_MIN)
    decision["model_name"] = results["model_name"]
    decision["model_version"] = results["model_version"]

    GATE_PATH.parent.mkdir(exist_ok=True)
    GATE_PATH.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Porte de gouvernance : {decision['status']}")
    print(f"Modèle : {decision['model_name']} version {decision['model_version']}")
    for reason in decision["blocks"]:
        print("  [BLOCAGE]", reason)
    for reason in decision["warnings"]:
        print("  [AVERTISSEMENT]", reason)

    if tag:
        tag_model_version(decision["model_name"], decision["model_version"], decision["status"])

    return 1 if decision["status"] == BLOQUE else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tag", action="store_true", help="ne pas écrire dans le registre MLflow")
    args = parser.parse_args()
    sys.exit(main(tag=not args.no_tag))