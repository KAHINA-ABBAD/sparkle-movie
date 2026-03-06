# Sparkle Movie 2 — Moteur de Recommandation avec Apache Spark

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5.1-orange)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![License](https://img.shields.io/badge/License-MIT-green)

Projet académique de niveau Master 1 — La Plateforme  
**Auteurs** : Kahina Abbad / Pape Ahmed

---

## Contexte et problématique

Les plateformes de streaming modernes (Netflix, Disney+, Amazon Prime) génèrent des milliards d'interactions utilisateurs chaque jour. La capacité à proposer des recommandations pertinentes est un facteur déterminant de rétention : selon Netflix, plus de 80 % du contenu consommé provient de recommandations algorithmiques.

Ce projet s'inscrit dans ce contexte : à partir du dataset public **MovieLens**, nous concevons, entraînons et industrialisons plusieurs moteurs de recommandation de films. L'enjeu est double — atteindre de bonnes performances prédictives **et** produire un système déployable en conditions proches de la production.

**Problématique centrale** : Comment concevoir un moteur de recommandation performant, scalable et maintenable, capable de personnaliser les suggestions pour chaque utilisateur à grande échelle ?

---

## Structure du projet

```
sparkle-movie/
│
├── notebooks/
│   ├── 01_exploration.ipynb        # EDA : chargement, nettoyage, analyse exploratoire
│   └── 02_modeling.ipynb           # Modélisation : ALS, Content-Based, KNN, évaluation
│
├── src/
│   ├── data_loader.py              # Chargement, nettoyage et sauvegarde des données
│   ├── train.py                    # Pipeline d'entraînement ALS avec logging des runs
│   ├── evaluate.py                 # Calcul des métriques et rapport comparatif
│   └── api.py                      # Service d'inférence FastAPI
│
├── config/
│   └── config.yaml                 # Configuration centrale (chemins, hyperparamètres, seuils)
│
├── monitoring/
│   └── monitoring_analysis.ipynb   # Analyse des métriques de charge et de dérive
│
├── data/
│   ├── raw/                        # Données brutes MovieLens (non versionné)
│   └── processed/                  # Données nettoyées au format Parquet (non versionné)
│
├── models/                         # Modèles ALS sauvegardés (non versionné)
├── logs/                           # Logs structurés des requêtes API (JSONL)
├── outputs/                        # Graphiques, rapports CSV et HTML générés
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── DEPLOYMENT.md
```

---

## Dataset MovieLens

- **Source** : [GroupLens Research — University of Minnesota](https://grouplens.org/datasets/movielens/)
- **Version utilisée** : `ml-latest-small` pour le développement (100 836 notes, 9 742 films, 610 utilisateurs), remplaçable par `ml-25m` (25 millions de notes) pour la mise à l'échelle
- **Fichiers** :
  - `ratings.csv` : notes attribuées par les utilisateurs aux films (userId, movieId, rating, timestamp)
  - `movies.csv` : métadonnées des films (movieId, title, genres)

La **sparsité** de la matrice utilisateurs x films est d'environ 98 %, ce qui est caractéristique des datasets de recommandation réels et justifie le choix d'algorithmes comme ALS.

### Téléchargement

```bash
mkdir -p data/raw && cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
mv ml-latest-small/* . && rm -rf ml-latest-small ml-latest-small.zip
```

---

## Installation et lancement

### Prérequis système

| Outil | Version requise | Vérification |
|---|---|---|
| Python | 3.12 | `python --version` |
| Java | 17 (LTS) | `java -version` |
| RAM disponible | 4 Go minimum | `free -h` |

> **Important** : Java 17 doit être défini comme version par défaut via `JAVA_HOME`.
> Java 21 est incompatible avec PySpark 3.5 en raison de restrictions sur les modules JVM.
> Voir la section Depannage ci-dessous si vous avez plusieurs versions Java installées.

### Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/votre-compte/sparkle-movie.git
cd sparkle-movie

# 2. Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Vérifier la configuration Java
echo $JAVA_HOME       # doit pointer vers java-17
java -version         # doit afficher openjdk 17.x.x

# 5. Lancer JupyterLab
jupyter lab
```

### Ordre d'exécution des notebooks

```
1. notebooks/01_exploration.ipynb   → EDA, nettoyage, génération de data/processed/
2. notebooks/02_modeling.ipynb      → Entraînement ALS + Content-Based + KNN + évaluation
```

Pour la partie industrialisation (Partie 2) :

```bash
python src/data_loader.py
python src/train.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## Approches de recommandation

### 1. Filtrage collaboratif — ALS (Alternating Least Squares)

ALS est un algorithme de **factorisation matricielle** distribué, natif de Spark MLlib.
Il décompose la matrice utilisateurs x films (très sparse) en deux matrices denses
de dimension réduite : une matrice utilisateurs U et une matrice films V, telles que
`R ≈ U × V^T`. Les facteurs latents capturent des préférences implicites sans nécessiter
de métadonnées explicites sur les films.

L'entraînement procède par alternance : on fixe V et on optimise U, puis on fixe U
et on optimise V, jusqu'à convergence. La régularisation L2 (`regParam`) prévient
le surapprentissage sur les utilisateurs avec peu de données.

**Optimisation des hyperparamètres** : les paramètres `rank`, `regParam` et `maxIter`
sont sélectionnés via une boucle de GridSearch manuelle. L'utilisation de
`TrainValidationSplit` de Spark est incompatible avec Python 3.12 (conflit entre
`multiprocessing.pool` et la connexion Py4J) — voir section Depannage.

| Paramètre | Grille explorée | Valeur retenue |
|---|---|---|
| `rank` | [10, 20] | voir notebook |
| `regParam` | [0.05, 0.1] | voir notebook |
| `maxIter` | [10, 15] | voir notebook |

### 2. Filtrage basé sur le contenu — TF-IDF + Similarité cosinus

Les films sont représentés dans un espace vectoriel construit par **TF-IDF** appliqué
aux genres. La similarité cosinus entre deux vecteurs mesure la proximité thématique
entre deux films, indépendamment de tout historique de notation.

Cette approche résout le **cold start sur les items** (un nouveau film peut être
recommandé dès sa création) mais génère un effet de bulle de filtres : l'utilisateur
reçoit principalement des films du même genre que ceux qu'il a déjà aimés.

### 3. Filtrage collaboratif par voisinage — User-Based KNN

On calcule la similarité cosinus entre chaque paire d'utilisateurs sur la matrice
user-item. Pour un utilisateur cible, on agrège les notes des k voisins les plus
proches (pondérées par leur similarité) pour prédire son intérêt pour les films non vus.

Cette approche est interprétable et ne nécessite pas de phase d'entraînement, mais elle
ne passe pas à l'échelle (complexité O(n²)) et est sensible à la sparsité de la matrice.

---

## Resultats

| Modèle | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Couverture |
|---|---|---|---|---|---|---|
| ALS baseline (rank=10, reg=0.1) | ~0.90 | ~0.70 | — | — | — | — |
| **ALS optimise** | **voir notebook** | **voir notebook** | **meilleur** | **meilleur** | **meilleur** | **elevee** |
| Content-Based (TF-IDF genres) | N/A | N/A | moyen | moyen | moyen | elevee |
| User-Based KNN (k=20) | N/A | N/A | moyen | moyen | moyen | faible |

Les valeurs exactes issues de l'exécution sont disponibles dans `outputs/evaluation_comparative.csv`.

**Modèle retenu pour le déploiement** : ALS optimisé — meilleure performance globale,
scalabilité native via Spark, support du `coldStartStrategy` pour la robustesse en production.

---

## Configuration

Tous les paramètres sont centralisés dans `config/config.yaml`.
Les valeurs peuvent être surchargées via des variables d'environnement
préfixées par `SPARKLE_` (ex : `SPARKLE_DATA_PATH_RATINGS`).

```yaml
data:
  path_ratings:       ./data/raw/ratings.csv
  path_movies:        ./data/raw/movies.csv
  min_ratings_user:   5
  min_ratings_movie:  5

model:
  als:
    rank:       10
    reg_param:  0.1
    max_iter:   15
    seed:       42
  evaluation:
    top_k:               10
    min_relevant_rating: 4.0

spark:
  driver_memory:      4g
  shuffle_partitions: 8

monitoring:
  drift_alert_threshold: 0.20
```

---

## Architecture de la solution deployee

```
+----------------------------------------------------------+
|                     Docker Container                     |
|                                                          |
|  data_loader.py  -->  train.py  -->  ALS Model (Parquet) |
|                                           |              |
|         +------------------------------------+           |
|         |         FastAPI Service            |           |
|         |  GET /recommendations?user_id=...  |           |
|         |  GET /health                       |           |
|         |  GET /metrics  (Prometheus)        |           |
|         |  GET /drift    (rapport derive)    |           |
|         +------------------------------------+           |
|                           |                              |
|   +-----------------------------------------------+     |
|   |  Module de monitoring                         |     |
|   |  - Logs JSONL par requete                    |     |
|   |  - Latence p50 / p95 par fenetre de 5 min   |     |
|   |  - Derive des genres (vs baseline)           |     |
|   |  - Test KS sur les scores                   |     |
|   +-----------------------------------------------+     |
+----------------------------------------------------------+
```

---

## Depannage

**`ConnectionRefusedError: [Errno 111]` pendant le GridSearch**

Ce problème est lié à l'utilisation de Python 3.12 avec `TrainValidationSplit` de Spark,
qui utilise `multiprocessing.pool` en interne. Le fork du processus coupe la connexion
Py4J (pont Python/JVM). La solution est de remplacer `TrainValidationSplit` par une
boucle GridSearch manuelle (implémentée dans `02_modeling.ipynb`).

**`JAVA_HOME` non défini ou pointant vers Java 21**

```bash
echo 'export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64' >> ~/.bashrc
echo 'export PATH=$JAVA_HOME/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

Relancer Jupyter depuis le terminal où `JAVA_HOME` est défini.

---

## References

- [Apache Spark MLlib — Collaborative Filtering](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- [MovieLens Dataset — GroupLens Research](https://grouplens.org/datasets/movielens/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Evidently AI — Model Monitoring](https://evidentlyai.com/)
- [Prometheus Python Client](https://github.com/prometheus/client_python)
- Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), 1-19.