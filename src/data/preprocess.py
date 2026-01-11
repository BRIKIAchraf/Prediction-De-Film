import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_raw_data(data_dir):
    """Charge les données brutes."""
    data_path = Path(data_dir)
    ratings = pd.read_csv(data_path / "ratings.csv")
    movies = pd.read_csv(data_path / "movies.csv")
    return ratings, movies

def clean_data(ratings):
    """Nettoie les données : conversion des dates, tri."""
    # Convertir le timestamp en datetime lisible
    ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
    
    # Trier par temps (crucial pour le splitting temporel)
    ratings = ratings.sort_values(by='timestamp')
    
    print(f"Data range: {ratings['timestamp'].min()} to {ratings['timestamp'].max()}")
    return ratings

def split_data_temporal(ratings, test_size=0.2):
    """
    Divise les données de manière temporelle.
    Les 80% plus anciennes notes sont pour le Train.
    Les 20% plus récentes sont pour le Test.
    C'est plus réaliste qu'un split aléatoire pour de la recommandation.
    """
    # Puisque les données sont déjà triées par temps
    train_size = int(len(ratings) * (1 - test_size))
    
    train = ratings.iloc[:train_size]
    test = ratings.iloc[train_size:]
    
    print(f"Train size: {len(train)}, Test size: {len(test)}")
    return train, test

def save_processed(train, test, output_dir):
    """Sauvegarde les datasets traités."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    train.to_csv(out_path / "train.csv", index=False)
    test.to_csv(out_path / "test.csv", index=False)
    print(f"Données sauvegardées dans {output_dir}")

def main():
    RAW_DIR = "data/raw/ml-latest-small"
    PROCESSED_DIR = "data/processed"
    
    print("--- Chargement ---")
    ratings, movies = load_raw_data(RAW_DIR)
    
    print("--- Nettoyage ---")
    ratings = clean_data(ratings)
    
    print("--- Splitting Temporel ---")
    train, test = split_data_temporal(ratings, test_size=0.2)
    
    print("--- Sauvegarde ---")
    save_processed(train, test, PROCESSED_DIR)

if __name__ == "__main__":
    main()
