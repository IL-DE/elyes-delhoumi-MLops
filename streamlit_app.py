"""Interface web Streamlit qui appelle l'API FastAPI de prédiction du churn."""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Prédiction du churn", layout="centered")


def api_en_ligne():
    """Renvoie True si l'API répond sur /health (timeout court : 2 secondes)."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == 200


with st.sidebar:
    st.header("État de l'API")
    if api_en_ligne():
        st.success("API en ligne")
    else:
        st.error("API hors ligne")
    st.caption(f"Adresse : {API_URL}")

st.title("Prédiction du départ d'un client")
st.write(
    "Renseignez les caractéristiques du client, puis lancez la prédiction. "
    "Le calcul est effectué par l'API FastAPI."
)

with st.form("formulaire_client"):
    credit_score = st.number_input(
        "Score de crédit", min_value=300, max_value=850, value=600, step=1
    )
    gender = st.selectbox("Genre", ["Female", "Male"], index=1)
    age = st.number_input("Âge", min_value=18, max_value=100, value=40, step=1)
    tenure = st.number_input(
        "Ancienneté (années)", min_value=0, max_value=10, value=3, step=1
    )
    balance = st.number_input(
        "Solde du compte", min_value=0.0, value=60000.0, step=1000.0
    )
    num_products = st.number_input(
        "Nombre de produits", min_value=1, max_value=4, value=2, step=1
    )
    has_card = st.selectbox("Carte de crédit", ["Non", "Oui"], index=1)
    is_active = st.selectbox("Membre actif", ["Non", "Oui"], index=1)
    salary = st.number_input(
        "Salaire estimé", min_value=0.0, value=50000.0, step=1000.0
    )
    submitted = st.form_submit_button("Prédire")

if submitted:
    # Mêmes clés que le schéma Pydantic de app.py (voir /docs)
    payload = {
        "CreditScore": credit_score,
        "Gender": 1 if gender == "Male" else 0,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active == "Oui" else 0,
        "EstimatedSalary": salary,
    }
    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.exceptions.RequestException:
        st.error(
            f"API injoignable à l'adresse {API_URL}. "
            "Vérifiez qu'elle est démarrée (uvicorn app:app)."
        )
    else:
        if response.status_code == 200:
            prediction = response.json()["prediction"]
            if prediction == 1:
                st.warning("Départ probable : le client risque de quitter la banque.")
            else:
                st.success("Fonctionnement normal : le client devrait rester.")
            st.metric("Prédiction brute (1 = part, 0 = reste)", prediction)
        elif response.status_code == 422:
            st.error("Données refusées par l'API (422) : vérifiez les valeurs saisies.")
        else:
            st.error(f"Erreur interne de l'API (code {response.status_code}).")
