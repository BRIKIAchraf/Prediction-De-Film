import pandas as pd
from surprise import SVD, Dataset, Reader
import pickle
from pathlib import Path

# Chemins
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def train_and_save_model():
    print("Chargement des données pour l'entraînement final...")
    # On recharge tout le dataset (Train + Test) pour la prod, ou juste Train selon la stratégie.
    # Ici, prenons Train pour être cohérent avec nos notebooks, mais en vrai prod on ré-entraîne souvent sur tout.
    df = pd.read_csv(PROCESSED_DIR / "train.csv")
    
    # Reader Surprise
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()
    
    print("Entraînement du modèle SVD (100 facteurs)...")
    # Paramètres fixés après nos explorations
    algo = SVD(n_factors=100, n_epochs=20, random_state=42)
    algo.fit(trainset)
    
    # Sauvegarde
    save_path = MODELS_DIR / "svd_model.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(algo, f)
    
    print(f"Modèle sauvegardé avec succès : {save_path}")

if __name__ == "__main__":
    train_and_save_model()
