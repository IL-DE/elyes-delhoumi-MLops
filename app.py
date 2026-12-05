"""API FastAPI exposant la fonction predict() du modèle de churn."""

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="API de prédiction du churn")

# Chargement unique, au démarrage du serveur
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


class ChurnFeatures(BaseModel):
    """Caractéristiques d'un client, dans l'ordre utilisé à l'entraînement."""

    CreditScore: int = Field(..., ge=300, le=850, description="Score de crédit")
    Gender: int = Field(..., ge=0, le=1, description="Genre encodé (0 ou 1)")
    Age: int = Field(..., ge=18, le=100, description="Âge en années")
    Tenure: int = Field(..., ge=0, le=10, description="Ancienneté en années")
    Balance: float = Field(..., ge=0, description="Solde du compte")
    NumOfProducts: int = Field(..., ge=1, le=4, description="Nombre de produits")
    HasCrCard: int = Field(..., ge=0, le=1, description="Carte de crédit (0/1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Membre actif (0/1)")
    EstimatedSalary: float = Field(..., ge=0, description="Salaire estimé")


@app.get("/health")
def health():
    """Indique si le service est démarré et si le modèle est chargé."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_churn(data: ChurnFeatures):
    """Renvoie 1 si le client risque de quitter la banque, 0 sinon."""
    features = [
        [
            data.CreditScore,
            data.Gender,
            data.Age,
            data.Tenure,
            data.Balance,
            data.NumOfProducts,
            data.HasCrCard,
            data.IsActiveMember,
            data.EstimatedSalary,
        ]
    ]
    try:
        result = predict(features, model=model, scaler=scaler)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}")
    return {"prediction": int(result[0])}
