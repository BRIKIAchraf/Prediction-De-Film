from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
from pathlib import Path
from typing import List

# --- Configuration ---
app = FastAPI(title="MovieLens Recommender API", version="1.0")

# Chemins relatifs (Attention : lancer l'API depuis la racine du projet d:/MovieLens)
MODEL_PATH = Path("models/svd_model.pkl")
MOVIES_PATH = Path("data/raw/ml-latest-small/movies.csv")
RATINGS_PATH = Path("data/raw/ml-latest-small/ratings.csv") 

# --- Global Data Cache ---
model = None
movies_df = None
all_movie_ids = []

# --- Schemas ---
class PredictionRequest(BaseModel):
    user_id: int
    movie_id: int

class RecommendationRequest(BaseModel):
    user_id: int
    top_k: int = 10

class MovieRecommendation(BaseModel):
    movie_id: int
    title: str
    predicted_rating: float

# --- Startup Event ---
@app.on_event("startup")
def load_assets():
    global model, movies_df, all_movie_ids
    
    # 1. Charger le Modèle
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run src/models/train_model.py first.")
    
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Model loaded.")

    # 2. Charger les Films
    movies_df = pd.read_csv(MOVIES_PATH)
    all_movie_ids = movies_df['movieId'].unique().tolist()
    print(f"Movies loaded: {len(all_movie_ids)} films.")

# --- Endpoints ---

@app.get("/")
def home():
    return {"message": "MovieLens Recommender API is Live!"}

@app.post("/predict_rating")
def predict_rating(request: PredictionRequest):
    """Prédit la note qu'un utilisateur donnerait à un film spécifique."""
    # Note: Surprise gère les user/items inconnus (cold start basic) en renvoyant la moyenne
    prediction = model.predict(request.user_id, request.movie_id)
    return {"user_id": request.user_id, "movie_id": request.movie_id, "prediction": prediction.est}

@app.post("/recommend", response_model=List[MovieRecommendation])
def recommend(request: RecommendationRequest):
    """
    Recommande le top K films pour un utilisateur.
    Stratégie simple : Prédire le score pour TOUS les films que l'utilisateur n'a pas vus (ou tous les films tout court pour simplifier).
    En prod, on utiliserait un AnnoyIndex ou Faiss pour ne pas tout scanner.
    """
    # Pour simplifier l'exemple, on score un sous-ensemble (ou tous si petit dataset)
    # Ici dataset small = 9000 films, c'est rapide.
    
    predictions = []
    
    # On prédit pour tous les films du catalogue
    for movie_id in all_movie_ids:
        # predict() renvoie un objet Prediction
        pred = model.predict(request.user_id, movie_id)
        predictions.append((movie_id, pred.est))
    
    # Trier par note prédite décroissante
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    # Prendre le top K
    top_k = predictions[:request.top_k]
    
    # Formater la réponse avec les titres
    results = []
    for movie_id, score in top_k:
        # Trouver le titre
        title = movies_df[movies_df['movieId'] == movie_id]['title'].values[0]
        results.append(MovieRecommendation(
            movie_id=movie_id,
            title=title,
            predicted_rating=score
        ))
        
    return results
