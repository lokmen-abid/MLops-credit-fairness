"""Génère un rapport lisible (Markdown) à partir des résultats d'évaluation.

Lit reports/evaluation.json et reports/gate.json, écrit reports/report.md.
Si une étape précédente a échoué (fichier absent), le rapport l'indique au
lieu de planter : il doit pouvoir être produit même en cas d'échec.

Usage (depuis la racine du dépôt) :
    python -m src.report
"""
import json
from pathlib import Path

EVALUATION_PATH = Path("reports") / "evaluation.json"
GATE_PATH = Path("reports") / "gate.json"
REPORT_PATH = Path("reports") / "report.md"


def _interval(low, high):
    return f"[{low:.2f} ; {high:.2f}]"


def build_report(evaluation, decision):
    """Retourne le rapport Markdown (fonction pure, testable)."""
    cv = evaluation["cv"]
    test = evaluation["test_info"]
    th = decision["thresholds"]

    lines = [
        "# Rapport d'évaluation du modèle",
        "",
        f"**Modèle** : {evaluation['model_name']} version {evaluation['model_version']}",
        "",
        f"## Décision de la porte de gouvernance : {decision['status']}",
        "",
    ]
    for reason in decision["blocks"]:
        lines.append(f"- BLOCAGE : {reason}")
    for reason in decision["warnings"]:
        lines.append(f"- Avertissement : {reason}")
    if not decision["blocks"] and not decision["warnings"]:
        lines.append("- Tous les critères sont satisfaits.")

    lines += [
        "",
        f"## Métriques (validation croisée : {cv['n']} personnes, "
        f"dont {cv['n_young']} de moins de 25 ans)",
        "",
        "| Métrique | Valeur | IC 95 % | Seuil |",
        "|---|---|---|---|",
        f"| AUC | {cv['auc']:.3f} | {_interval(cv['auc_low'], cv['auc_high'])} | ≥ {th['auc_min']} |",
        f"| Disparate impact | {cv['di']:.3f} | {_interval(cv['di_low'], cv['di_high'])} | ≥ {th['di_min']} |",
        f"| Equal opportunity | {cv['eo']:.3f} | {_interval(cv['eo_low'], cv['eo_high'])} | information |",
        "",
        "## Jeu de test (information seulement)",
        "",
        f"AUC {test['auc']:.3f} ; DI {test['di']:.2f} ; EO {test['eo']:.2f} ; "
        f"{test['n_young']} personnes de moins de 25 ans dans le test.",
        "",
    ]
    return "\n".join(lines)


def main():
    if EVALUATION_PATH.exists() and GATE_PATH.exists():
        evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        decision = json.loads(GATE_PATH.read_text(encoding="utf-8"))
        report = build_report(evaluation, decision)
    else:
        report = (
            "# Rapport d'évaluation du modèle\n\n"
            "Évaluation non disponible : une étape précédente du pipeline a échoué.\n"
        )

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("Rapport écrit dans", REPORT_PATH)


if __name__ == "__main__":
    main()