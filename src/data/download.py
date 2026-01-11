import requests
import zipfile
import os
from pathlib import Path

# Configuration
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")

def download_file(url, save_path):
    print(f"Téléchargement de {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(save_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Fichier sauvegardé : {save_path}")

def extract_zip(zip_path, extract_to):
    print(f"Extraction de {zip_path} vers {extract_to}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction terminée.")

def main():
    # Création des dossiers si nécessaire
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    zip_filename = RAW_DATA_DIR / "ml-latest-small.zip"

    # 1. Télécharger
    if not zip_filename.exists():
        download_file(DATASET_URL, zip_filename)
    else:
        print("Le fichier zip existe déjà.")

    # 2. Extraire
    # On extrait directement dans data/raw, cela créera un sous-dossier ml-latest-small
    extract_zip(zip_filename, RAW_DATA_DIR)
    
    print("\nDataset prêt dans data/raw/ml-latest-small")
    print("Fichiers disponibles :")
    for f in (RAW_DATA_DIR / "ml-latest-small").glob("*"):
        print(f" - {f.name}")

if __name__ == "__main__":
    main()
