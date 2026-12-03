# MLops-credit-fairness

Projet éducatif MLOps : un pipeline CI/CD pour un modèle de scoring de crédit, qui **évalue l'équité du modèle et bloque automatiquement sa publication s'il est biaisé**.

- **Données** : German Credit (1000 personnes, OpenML `credit-g`). Groupe sensible : moins de 25 ans (149 personnes).
- **Modèle** : régression logistique (scikit-learn), prétraitement inclus dans un `Pipeline`.
- **Équité** : *disparate impact* (règle des 80 %) et *equal opportunity*, avec intervalles de confiance par bootstrap.
- **Traçabilité** : MLflow (paramètres, métriques, registre de modèles, statut de la porte).
- **Automatisation** : GitHub Actions (tests, entraînement, évaluation, porte, rapport, image Docker).
- **Déploiement (simulé)** : API FastAPI dans une image Docker publiée sur GHCR, uniquement si la porte est passée.

> Projet d'apprentissage : le déploiement est simulé et le jeu de données est ancien. Ce n'est pas un système de crédit réel.

## Le pipeline

```
push ──► tests ──► train ──► evaluate ──► gate ──► export ──► image Docker ──► GHCR
                                            │
                                            └─ BLOQUE : le job échoue, rien n'est exporté ni publié
                            (le rapport est généré dans tous les cas)
```

| Étape | Fichier | Rôle |
|---|---|---|
| Données | `src/data.py` | Chargement, séparation train/test (graine 42), groupe des moins de 25 ans |
| Modèle | `src/model.py` | Pipeline de prétraitement + régression logistique |
| Entraînement | `src/train.py` | Entraîne, journalise dans MLflow, enregistre la version avec l'alias `candidate` |
| Évaluation | `src/evaluate.py` | Validation croisée à 5 plis sur les 1000 personnes : AUC, DI, EO et leurs IC à 95 % |
| Porte | `src/gate.py` | Décision `ACCEPTE` / `AVERTISSEMENT` / `BLOQUE`, code de sortie 1 si bloqué |
| Rapport | `src/report.py` | `reports/report.md`, affiché dans le résumé du run GitHub |
| Export | `src/export.py` | Écrit le modèle accepté dans `model/` |
| API | `src/api.py` | `/health`, `/info`, `/predict` |

### Règle de la porte

La décision compare l'**intervalle de confiance à 95 %** de chaque métrique au seuil, et non la valeur seule :

| Situation de l'IC par rapport au seuil | Décision |
|---|---|
| Borne haute sous le seuil (écart net) | **BLOQUE** |
| Seuil à l'intérieur de l'IC (écart non démontré) | **AVERTISSEMENT** (le pipeline continue) |
| Borne basse au-dessus du seuil | OK |

Seuils : AUC ≥ 0,70 et DI ≥ 0,8. L'*equal opportunity* est affichée à titre d'information.

## Résultats

Modèle normal (validation croisée, 1000 personnes) :

| Métrique | Valeur | IC 95 % |
|---|---|---|
| AUC | 0,785 | [0,75 ; 0,81] |
| Disparate impact | 0,804 | [0,70 ; 0,90] |
| Equal opportunity | 0,817 | [0,71 ; 0,93] |

Le DI est proche du seuil et son IC le contient : la porte donne **AVERTISSEMENT** (pas de preuve de biais, pas de preuve d'équité). Le groupe des moins de 25 ans est trop petit pour que l'IC passe entièrement au-dessus de 0,8.

Modèle volontairement biaisé (démo) : la borne haute de l'IC du DI tombe à 0,64, sous 0,8. La porte donne **BLOQUE**, le job `publish` n'est pas lancé et aucun modèle n'est exporté.

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/lokmen-abid/MLops-credit-fairness.git
cd MLops-credit-fairness
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Utilisation

Depuis la racine du dépôt :

```powershell
python -m pytest              # tests
python -m src.train           # entraîne et enregistre le modèle (alias "candidate")
python -m src.evaluate        # évalue le candidat
python -m src.gate            # décision ; echo $LASTEXITCODE -> 1 si bloqué
python -m src.report          # écrit reports/report.md
python -m src.export          # exporte le candidat dans model/
mlflow ui --backend-store-uri sqlite:///mlflow.db   # interface MLflow
```

Les tests de données réelles ont besoin d'internet (marqueur `network`) ; les autres tournent hors ligne.

### API

```powershell
$env:MODEL_DIR = "model"
python -m uvicorn src.api:app --port 8000
```

Documentation interactive : `http://127.0.0.1:8000/docs`. Exemple de requête : corps `{"features": {...}}` (voir `model/example_input.json`).

### Image Docker

```powershell
docker build -t credit-fairness .
docker run -p 8000:8000 credit-fairness
```

L'image publiée par le CI se trouve dans les *Packages* du dépôt GitHub (`ghcr.io/lokmen-abid/mlops-credit-fairness`).

## Démonstration : modèle biaisé bloqué

Le modèle biaisé (`src/biased.py`) retire 0,2 à la probabilité de bon payeur des moins de 25 ans. Le biais est dans la **recette** du modèle, car `evaluate.py` ré-entraîne une copie de la recette sur les vraies données : un biais placé dans les étiquettes ne serait pas détecté.

- **En local** :
  ```powershell
  $env:MODEL_VARIANT = "biased"
  python -m src.train; python -m src.evaluate; python -m src.gate
  Remove-Item Env:MODEL_VARIANT
  ```
- **Sur GitHub** : Actions, CI, *Run workflow*, choisir la variante `biased`. Le job `pipeline` échoue à l'étape « Porte de gouvernance » et `publish` n'est pas exécuté.

## Limites

- Jeu de données ancien (années 1990, Allemagne), sans lien avec un contexte canadien.
- Une seule définition de l'équité par groupe (âge), alors que plusieurs existent et peuvent se contredire.
- Groupes de petite taille : l'incertitude est grande, la porte ne peut pas donner un `ACCEPTE` net.
- L'IC par bootstrap ne mesure pas la variabilité due à l'entraînement ; le bruit entre graines a été mesuré à part (`scripts/measure_noise.py`).
- La porte évalue la recette du modèle (validation croisée), pas le modèle exact enregistré.
- Le déploiement est simulé : aucun service réel, pas de surveillance en production.

## Structure

```
src/        code du pipeline et de l'API
tests/      tests pytest
scripts/    mesure du bruit d'évaluation
.github/    workflow CI
Dockerfile  image de l'API
```

## Licence

Voir `LICENSE`.