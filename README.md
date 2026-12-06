# 🛡️ Bug Detector AI — Application Complète (`projet/`)

Application complète de détection de bugs et vulnérabilités dans des fonctions en langage **C**, propulsée par **CodeBERT** (`microsoft/codebert-base`) et une API **FastAPI** avec interface web **Bleu Ciel & Blanc** (Accueil + Place de Test).

---

## 📁 Architecture du projet

```text
projet/
├── .github/
│   └── workflows/
│       └── ci-cd.yml            # Pipeline CI/CD GitHub Actions (Flake8, Pytest, Docker)
├── app/                         # Couche Application (FastAPI + Interface Web)
│   ├── __init__.py
│   ├── main.py                  # Point d'entrée API (/predict, /predict_batch, /healthz)
│   ├── codebert_predictor.py    # Chargeur et prédicteur CodeBERT
│   ├── index.html               # Interface Web Bleu Ciel & Blanc (Accueil + Place de Test)
│   └── README.md
├── core/                        # Logique métier & configuration
│   ├── __init__.py
│   ├── config.py                # Résolution automatique vers ../bug_detector_models
│   ├── logging.py
│   ├── data_loader.py           # Chargement des jeux de données Parquet
│   ├── preprocessing.py         # Nettoyage C + 46 métriques de complexité/sécurité
│   ├── models.py                # Fabrique ML (LR, RF, SVM, XGBoost, Voting, Stacking)
│   ├── codebert_model.py
│   ├── codebert_dataset.py
│   └── README.md
├── pipeline/                    # Pipelines d'entraînement & évaluation
│   ├── __init__.py
│   ├── training.py
│   ├── evaluation.py
│   ├── codebert_training.py
│   ├── codebert_evaluation.py
│   └── README.md
├── utils/                       # Utilitaires, métriques et graphiques
│   ├── __init__.py
│   ├── helpers.py
│   ├── metrics.py
│   ├── visualization.py
│   └── README.md
├── data/                        # Jeu de données QEMU & FFmpeg (Parquet)
│   ├── raw/
│   └── README.md
├── models/                      # Dossier modèles (fallback si bug_detector_models absent)
│   └── README.md
├── notebooks/                   # Notebook Google Colab
│   └── train_bug_detector_colab.ipynb
├── tests/                       # Tests automatisés Pytest
│   ├── test_preprocessing.py
│   └── test_app.py
├── train.py                     # Entraînement ML classique
├── train_codebert.py            # Entraînement CodeBERT
├── Dockerfile                   # Conteneurisation Docker
├── .dockerignore
├── .gitignore
├── requirements.txt
├── Rapport_Projet_BugDetector.pdf
└── README.md
```

---

## 🧠 Modèles utilisés

Par défaut, [core/config.py](core/config.py) détecte automatiquement les poids déjà présents dans **`../bug_detector_models/`** :
- `bug_detector_models/codebert_bug_detector/` (Modèle Transformer principal utilisé par l'API)
- `bug_detector_models/tfidf_vectorizer.pkl`, `code_features_names.pkl`, `best_bug_detector.pkl` (fallback ML classique)

---

## 🚀 Comment lancer l'application

### 1. Se placer dans le dossier `projet`
```bash
cd projet
```

### 2. Installer les dépendances (si ce n'est pas déjà fait)
```bash
pip install -r requirements.txt
```

### 3. Lancer le serveur FastAPI
```bash
python -m app.main
```
*(Ou avec rechargement automatique : `uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`)*

### 4. Ouvrir l'interface et l'API
- **Interface Web (Bleu Ciel & Blanc)** : http://localhost:8000
  - **Accueil** : Présentation et statut du modèle actif.
  - **Place de Test** : Collage de code C ou import de fichier `.c/.h`, exemples rapides et rapport détaillé.
- **Documentation Swagger** : http://localhost:8000/docs
- **Vérification santé / modèle** : http://localhost:8000/healthz

---

## 🧪 Tests & CI/CD

Lancer les tests localement :
```bash
pytest -v tests/
```

Construire et lancer avec Docker :
```bash
docker build -t bug-detector-ai .
docker run -p 8000:8000 bug-detector-ai
```
