# Projet : Système de Recommandation de Films (MovieLens)

Ce document sert de fil conducteur pour tout le projet. Nous allons construire un système de recommandation complet, de l'exploration des données jusqu'au déploiement en production.

---

## 1. Objectifs et Contexte

### 1.1. Contexte
Les plateformes de streaming (Netflix, Disney+, etc.) disposent de catalogues immenses. Pour aider les utilisateurs à trouver du contenu pertinent, elles utilisent des **systèmes de recommandation**. Nous allons simuler ce contexte en utilisant le dataset public **MovieLens**.

### 1.2. Objectifs Business
*   **Améliorer l'expérience utilisateur** : Proposer des films qui correspondent aux goûts de l'utilisateur.
*   **Augmenter la consommation** : Plus les recommandations sont pertinentes, plus l'utilisateur regarde de films.
*   **Réduire le "Churn"** : Un utilisateur satisfait reste abonné.

### 1.3. Objectifs Techniques
*   **Pipeline de Données** : Automatiser le téléchargement et le nettoyage.
*   **Modélisation** : Implémenter et comparer plusieurs approches (Filtrage Collaboratif, Factorisation de Matrice, Deep Learning).
*   **Évaluation** : Utiliser des métriques robustes (RMSE, MAP@K) pour valider les performances.
*   **Industrialisation (MLOps)** : Versionner les modèles, tracker les expériences (MLflow), et déployer via une API (FastAPI).

### 1.4. Architecture Globale
Le système suivra une architecture en couches :
1.  **Data Layer** : Ingestion (MovieLens), Stockage (CSV/Parquet).
2.  **Processing Layer** : Nettoyage, Feature Engineering (Pandas/NumPy).
3.  **Modeling Layer** : Entraînement des modèles (Scikit-Learn, Surprise, PyTorch).
4.  **Serving Layer** : API REST (FastAPI) exposant l'endpoint `/recommend`.
5.  **Application Layer** : Interface Utilisateur (Streamlit) pour interagir avec le système.

### 1.5. Métriques de Succès
*   **Précision (Rating Prediction)** : RMSE (Root Mean Square Error). On veut minimiser l'erreur entre la note prédite et la note réelle.
*   **Pertinence (Ranking)** : Recall@K et Precision@K. Sur les K films recommandés, combien sont pertinents ?

---

## 2. Description des Données (MovieLens)

Nous utiliserons le dataset **MovieLens Latest Small** pour le développement (rapide) et potentiellement la version complète pour le modèle final.

### Fichiers Principaux :
*   `ratings.csv` : Le cœur du dataset. Contient les notes données par les utilisateurs aux films.
    *   Colonnes : `userId`, `movieId`, `rating` (0.5 à 5.0), `timestamp`.
*   `movies.csv` : Les métadonnées des films.
    *   Colonnes : `movieId`, `title`, `genres`.
*   `tags.csv` : Mots-clés donnés par les utilisateurs.
*   `links.csv` : Liens vers IMDB/TMDB.

---

## 3. Plan de Développement (Roadmap)

1.  **Phase 1 : Setup & Exploration (EDA)**
    *   Mise en place de l'environnement Python.
    *   Script de téléchargement automatique.
    *   Analyse exploratoire : distribution des notes, films les plus populaires, sparsité de la matrice.

2.  **Phase 2 : Prétraitement & Baseline**
    *   Nettoyage des données.
    *   Création d'un modèle "Baseline" (ex: recommander la moyenne globale ou la moyenne par film).

3.  **Phase 3 : Modélisation (Collaborative Filtering)**
    *   Approche Memory-Based (User-User, Item-Item).
    *   Approche Model-Based (SVD, Matrix Factorization avec Surprise).

4.  **Phase 4 : Deep Learning (Optionnel/Avancé)**
    *   Embeddings Utilisateurs/Items avec PyTorch/TensorFlow.

5.  **Phase 5 : MLOps & Déploiement**
    *   Tracking avec MLflow.
    *   API avec FastAPI.
    *   Dashboard avec Streamlit.

---
Ce projet est conçu pour être itératif. Nous commencerons simple et ajouterons de la complexité progressivement.

---

## 4. Évaluation Avancée

### 4.1. Métriques de Ranking
Au-delà du RMSE (Rating Prediction), nous évaluerons la qualité du classement (Ranking) :
*   **Precision@K** : Proportion de films pertinents dans le Top K.
*   **Recall@K** : Proportion de films pertinents retrouvés parmi tous les pertinents.
*   **NDCG@K (Normalized Discounted Cumulative Gain)** : Prend en compte la position des éléments pertinents (mieux vaut un bon film en 1ère position qu'en 10ème).
*   **MRR (Mean Reciprocal Rank)** : Inverse du rang du premier élément pertinent.

### 4.2. Stratégies de Validation
*   **Rating Prediction vs Ranking** : On ne maximise pas les mêmes métriques.
*   **Offline vs Online** : On commence par une évaluation Offline (sur données historiques) avant de simuler l'Online.
*   **Splitting Temporel** : Indispensable pour les séries temporelles (ex: train sur T1->T2, test sur T3). Ne pas mélanger le futur et le passé.
*   **Leave-One-Out** : Pour chaque utilisateur, on cache sa dernière note pour le test.
*   **Gestion du Cold-Start** : Évaluer spécifiquement sur les nouveaux utilisateurs/films (User/Item Cold-Start).

---

## 5. Feature Engineering Approfondi

### 5.1. Utilisateurs
*   **Profils** : Moyenne des notes, écart-type (tendance à noter sévèrement ou non), nombre de votes.
*   **Historique** : Genres préférés (pondérés par le temps), récence de la dernière activité.

### 5.2. Films (Items)
*   **Contenu** : One-Hot Encoding des Genres, Année de sortie (extraite du titre).
*   **Popularité** : Nombre de votes, moyenne glissante.
*   **Embeddings** : Vecteurs denses appris (via Matrix Factorization ou Deep Learning) capturant la sémantique latente.

---

## 6. Pipeline MLOps & Industrialisation

Le projet suivra un rigoureux cycle de vie MLOps :

1.  **Tracking (MLflow)** :
    *   Logger les hyperparamètres (learning rate, factors...).
    *   Logger les métriques (RMSE, NDCG).
    *   Comparer les runs graphiquement.
2.  **Versioning** :
    *   **Code** : Git + GitHub.
    *   **Data** : DVC (Data Version Control) pour suivre l'évolution du dataset.
    *   **Modèles** : MLflow Model Registry.
3.  **Qualité Logicielle** :
    *   Tests unitaires (Check data types, output shapes).
    *   Data Validation (Great Expectations) : Vérifier que `rating` est entre 0.5 et 5.0.
4.  **Packaging** :
    *   Création d'images Docker pour l'API.

---

## 7. Pipeline de Bout-en-Bout

Nous implémenterons un pipeline clair :
`Ingestion -> Feature Engineering -> Entraînement -> Évaluation -> Versioning -> Packaging -> Déploiement -> Inférence -> Monitoring`

---

## 8. Benchmarking & Scalabilité

### 8.1. Comparaison Multi-Modèles
Nous comparerons systématiquement :
*   *Baseline* : Simples moyennes.
*   *Memory-Based* : KNN (Attention à la scalabilité).
*   *Model-Based* : SVD / ALS (Bon compromis).
*   *Deep Learning* : Neural Collaborative Filtering (NCF) pour la performance maximale.

### 8.2. Critères de Performance
*   **RMSE / NDCG** (Qualité).
*   **Latence d'inférence** (Temps de réponse de l'API).
*   **Scalabilité** : comportement face à l'augmentation du nombre d'utilisateurs.
*   **Gestion de la Sparsité** : Capacité à gérer peu de données par utilisateur.

---

## 9. Scénarios d'Utilisation (UX)

L'interface et l'API devront répondre à ces cas :
1.  **"Pour Vous"** : Recommandation personnalisée classique.
2.  **"Tendances Actuelles"** : Top films du moment (non personnalisé, utile pour le Cold-Start).
3.  **"Similaires à ce film"** : Item-Item recommendation (Si vous avez aimé X...).

---

## 10. Livrables Finaux

*   [ ] **Code Source** : Propre, commenté, structuré en modules (`src/`).
*   [ ] **Notebooks** : Pédagogiques pour l'EDA et les prototypes.
*   [ ] **API** : Dockerisée avec FastAPI.
*   [ ] **Dashboard** : Streamlit pour la démo.
*   [ ] **Rapport** : `PROJECT_PLAN.md` mis à jour et un tableau comparatif final des modèles.
*   [ ] **Documentation** : Guide d'installation et `README.md`.

## 11. Enrichissement (Optionnel)
*   Appel API TMDB pour récupérer les affiches de films dans l'interface Streamlit.
