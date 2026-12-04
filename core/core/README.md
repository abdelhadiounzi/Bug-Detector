# Core Module

Composants fondamentaux du projet Bug Detector :
- `config.py` : Configuration centralisée et détection automatique des modèles dans `bug_detector_models/`.
- `logging.py` : Journalisation structurée.
- `data_loader.py` : Chargement des jeux de données Parquet.
- `preprocessing.py` : Nettoyage du code C et extraction de 46 métriques de complexité/sécurité.
- `models.py` : Fabrique des modèles ML classiques et grilles d'hyperparamètres.
- `codebert_model.py` & `codebert_dataset.py` : Modèle et dataset PyTorch pour CodeBERT.
