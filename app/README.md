# App Module

Couche API FastAPI et interface web (Bleu Ciel & Blanc) :
- `main.py` : API REST (`/`, `/predict`, `/predict_batch`, `/health`, `/healthz`, `/version`).
- `codebert_predictor.py` : Inférence avec le modèle CodeBERT de `bug_detector_models/`.
- `index.html` : Interface web composée d'un **Accueil** et d'une **Place de Test**.
