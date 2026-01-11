import streamlit as st
import requests
import pandas as pd

# Configuration de la page
st.set_page_config(page_title="MovieLens Recommender", layout="wide")

API_URL = "http://127.0.0.1:8002"

st.title("🎬 Système de Recommandation de Films")
st.markdown("""
Bienvenue sur l'interface de démonstration.
Ce système utilise un modèle de **Filtrage Collaboratif (SVD)** entraîné sur le dataset MovieLens Small.
""")

# Sidebar pour les contrôles
st.sidebar.header("Paramètres Utilisateur")
user_id = st.sidebar.number_input("Entrez votre User ID", min_value=1, max_value=610, value=1)
top_k = st.sidebar.slider("Nombre de recommandations", 5, 20, 10)

if st.sidebar.button("Obtenir des recommandations"):
    try:
        # Appel à l'API
        payload = {"user_id": user_id, "top_k": top_k}
        with st.spinner('Le modèle réfléchit...'):
            response = requests.post(f"{API_URL}/recommend", json=payload)
        
        if response.status_code == 200:
            recommendations = response.json()
            
            st.success(f"Voici les {top_k} films recommandés pour l'utilisateur {user_id} :")
            
            # Affichage en grille ou liste
            # Création d'un DataFrame pour un affichage propre
            df_res = pd.DataFrame(recommendations)
            
            # On affiche les colonnes intéressantes
            st.dataframe(
                df_res[['title', 'predicted_rating']].style.format({"predicted_rating": "{:.2f}"}),
                use_container_width=True
            )
            
            # (Optionnel) Ajout visuel si on avait des images
            # st.image(...)
            
        else:
            st.error(f"Erreur API : {response.text}")
            
    except requests.exceptions.ConnectionError:
        st.error("Impossible de se connecter à l'API. Assurez-vous d'avoir lancé `uvicorn src.api.main:app --reload`.")

st.markdown("---")
st.header("🔍 Prédire une note pour un film spécifique")

col1, col2 = st.columns(2)
with col1:
    movie_id_input = st.number_input("Movie ID", min_value=1, value=1)
with col2:
    if st.button("Prédire la note"):
        try:
            payload = {"user_id": user_id, "movie_id": movie_id_input}
            response = requests.post(f"{API_URL}/predict_rating", json=payload)
            if response.status_code == 200:
                data = response.json()
                st.info(f"Note prédite : **{data['prediction']:.2f} / 5.0**")
        except Exception as e:
            st.error(f"Erreur : {e}")
