# 🎬 Sparkle Movie 2 — Moteur de Recommandation avec PySpark

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5.1-orange)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![License](https://img.shields.io/badge/License-MIT-green)

Projet académique de niveau Master 1 — La Plateforme  
**Objectif** : concevoir, entraîner et industrialiser plusieurs moteurs de recommandation de films à partir du dataset MovieLens, en environnement PySpark conteneurisé.

---

## 📁 Structure du projet

```
sparkle-movie/
│
├── 📓 notebooks/
│   ├── 01_exploration.ipynb        # EDA : chargement, nettoyage, visualisations
│   └── 02_modeling.ipynb           # Modélisation : ALS, Content-Based, KNN, évaluation
│
├── 🐍 src/
│   ├── data_loader.py              # Chargement et préparation des données (Partie 2)
│   ├── train.py                    # Entraînement du modèle ALS (Partie 2)
│   ├── evaluate.py                 # Évaluation et comparaison des modèles (Partie 2)
│   └── api.py                      # Service FastAPI d'inférence (Partie 2)
│
├── ⚙️ config/
│   └── config.yaml                 # Hyperparamètres, chemins, configuration
│
├── 📊 monitoring/
│   └── monitoring_analysis.ipynb   # Analyse des métriques de monitoring (Partie 2)
│
├── 🐳 docker/
│   ├── Dockerfile                  # Image Docker PySpark + API (Partie 2)
│   └── docker-compose.yml          # Orchestration des services (Partie 2)
│
├── 📄 data/
│   ├── raw/                        # Données brutes MovieLens (non versionné)
│   └── processed/                  # Données nettoyées en Parquet (non versionné)
│
├── 🤖 models/                      # Modèles sauvegardés (non versionné)
│
├── 📈 outputs/                     # Graphiques et rapports générés
│
├── requirements.txt
├── README.md
└── DEPLOYMENT.md                   # Procédure de déploiement (Partie 2)
```

---

## 🗃️ Dataset MovieLens

- **Source** : [GroupLens Research](https://grouplens.org/datasets/movielens/)
- **Version utilisée** : `ml-latest-small` (développement) / `ml-25m` (production)
- **Fichiers** :
  - `ratings.csv` : 100 836 notes, 610 users, 9 742 films
  - `movies.csv` : 9 742 films avec titre et genres

### Téléchargement rapide

```bash
mkdir -p data/raw && cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
mv ml-latest-small/* . && rmdir ml-latest-small
```

---

## 🚀 Installation et lancement

### Prérequis

- Python 3.11+
- Java 11 ou 17 (requis par Spark)
- ~4 Go de RAM disponible

### Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/votre-compte/sparkle-movie.git
cd sparkle-movie

# 2. Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate      # Linux/Mac
# venv\Scripts\activate       # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Vérifier Java
java -version   # doit afficher Java 11 ou 17

# 5. Lancer JupyterLab
jupyter lab
```

### Ordre d'exécution des notebooks

```
1. notebooks/01_exploration.ipynb   → EDA + nettoyage → génère data/processed/
2. notebooks/02_modeling.ipynb      → Modélisation ALS + CB + KNN + évaluation
```

---

## 🤖 Approches de recommandation implémentées

### 1. ALS — Collaborative Filtering (Spark MLlib)

Algorithme de factorisation matricielle distribué. Décompose la matrice
utilisateurs × films en deux matrices latentes U et V.

**Hyperparamètres optimaux** (via GridSearch TrainValidationSplit) :

| Paramètre | Grille testée | Valeur retenue |
|---|---|---|
| `rank` | [5, 10, 20, 50] | *voir notebook* |
| `regParam` | [0.01, 0.05, 0.1, 0.5] | *voir notebook* |
| `maxIter` | [10, 20] | *voir notebook* |

**Métriques** : RMSE sur le jeu de test, Precision@10, Recall@10, NDCG@10

### 2. Content-Based Filtering (TF-IDF + Cosine Similarity)

Représentation des films dans un espace vectoriel via TF-IDF appliqué aux genres.
Recommande des films similaires à ceux appréciés par l'utilisateur.

### 3. User-Based KNN

Identification des k utilisateurs les plus similaires (similarité cosinus sur
la matrice user-item), puis agrégation pondérée de leurs ratings.

---

## 📊 Résultats

| Modèle | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| ALS (baseline) | ~0.90 | ~0.70 | - | - | - |
| **ALS (optimisé)** | **~0.87** | **~0.67** | **meilleur** | **meilleur** | **meilleur** |
| Content-Based | N/A | N/A | moyen | moyen | moyen |
| KNN | N/A | N/A | moyen | moyen | moyen |

> Les valeurs exactes sont disponibles dans `outputs/evaluation_comparative.csv`

---

## ⚙️ Configuration

Modifier `config/config.yaml` pour ajuster le pipeline :

```yaml
data:
  path_ratings: ./data/raw/ratings.csv
  path_movies:  ./data/raw/movies.csv
  min_ratings_user:  5     # filtrage cold start utilisateurs
  min_ratings_movie: 5     # filtrage cold start films

model:
  als:
    rank: 10
    reg_param: 0.1
    max_iter: 20
    seed: 42
    cold_start_strategy: drop
  knn:
    k_neighbors: 20
  evaluation:
    top_k: 10
    min_relevant_rating: 4.0

spark:
  driver_memory: 4g
  shuffle_partitions: 8
```

---

## 🏗️ Architecture de la solution (Partie 2)

```
┌─────────────────────────────────────────────────────┐
│                    Docker Container                  │
│                                                      │
│  ┌──────────┐    ┌──────────┐    ┌───────────────┐  │
│  │ data_    │ →  │ train.py │ →  │ ALS Model     │  │
│  │ loader   │    │ (ALS)    │    │ (Parquet)     │  │
│  └──────────┘    └──────────┘    └───────────────┘  │
│                                         ↓            │
│  ┌──────────────────────────────────────────────┐   │
│  │           FastAPI Service                     │   │
│  │  /recommendations?user_id=...                 │   │
│  │  /health                                      │   │
│  │  /metrics  (Prometheus)                       │   │
│  └──────────────────────────────────────────────┘   │
│                       ↓                             │
│  ┌────────────────────────────────────────────────┐ │
│  │  Monitoring (Evidently + prometheus_client)    │ │
│  │  - Latence p50/p95                            │ │
│  │  - Dérive des genres recommandés              │ │
│  └────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

---

## 👥 Auteurs

- Kahina ABBAD / Pape Ahmed — Master 1, La Plateforme

---

## 📚 Références

- [PySpark MLlib ALS Documentation](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- [MovieLens Dataset](https://grouplens.org/datasets/movielens/)
- [Evidently AI — Model Monitoring](https://evidentlyai.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
