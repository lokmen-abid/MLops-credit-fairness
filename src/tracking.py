"""Configuration MLflow partagée par train.py, evaluate.py et gate.py.

Un seul endroit définit où MLflow écrit : tous les scripts voient donc
les mêmes expériences et le même registre de modèles.
"""
import mlflow

TRACKING_URI = "sqlite:///mlflow.db"   # base locale : runs + registre de modèles
EXPERIMENT_NAME = "credit-fairness"
MODEL_NAME = "credit-scoring"          # nom du modèle dans le registre
CANDIDATE_ALIAS = "candidate"          # alias du dernier modèle entraîné


def setup_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)