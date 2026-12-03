# Image de l'API de scoring de crédit.
# Construire (depuis la racine, après `python -m src.export`) :
#   docker build -t credit-scoring:local .
# Lancer :
#   docker run --rm -p 8000:8000 credit-scoring:local

# Même version de Python qu'en local et dans la CI
FROM python:3.12-slim

WORKDIR /app

# 1) Les dépendances d'abord : cette couche est réutilisée tant que
#    requirements.txt ne change pas, ce qui accélère les builds suivants.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Puis le code et le modèle exporté (ils changent plus souvent)
COPY src/ src/
COPY model/ model/

ENV MODEL_DIR=/app/model

EXPOSE 8000

# 0.0.0.0 : écouter sur toutes les interfaces du conteneur. Avec 127.0.0.1,
# le service ne serait pas joignable depuis votre machine.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]