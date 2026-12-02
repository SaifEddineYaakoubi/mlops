"""API REST FastAPI : expose la fonction predict() du modèle de churn.

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive (Swagger) : http://127.0.0.1:8000/docs
"""

import os
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import MODEL_PATH
from model_pipeline import load_model, predict_model

# Ordre EXACT des colonnes vues par le modèle pendant l'entraînement
COLONNES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
# LabelEncoder (ordre alphabétique) : Female -> 0, Male -> 1
CODE_GENRE = {"Female": 0, "Male": 1}

app = FastAPI(
    title="API de prédiction du churn bancaire",
    description="Prédit si un client va quitter la banque (1) ou rester (0).",
    version="1.0.0",
)

_model = None


def get_model():
    """Charge le modèle depuis le disque au premier appel, puis le garde.

    Returns:
        Le modèle entraîné.

    Raises:
        HTTPException: 503 si le fichier du modèle est introuvable.
    """
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail=f"Modèle introuvable ({MODEL_PATH}). Entraînez-le d'abord.",
            )
        _model = load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    return _model


class Client(BaseModel):
    """Caractéristiques d'un client de la banque."""

    CreditScore: int = Field(ge=0, description="Score de crédit")
    Gender: Literal["Female", "Male"] = Field(description="Genre")
    Age: int = Field(ge=18, le=120, description="Âge en années")
    Tenure: int = Field(ge=0, description="Ancienneté (années)")
    Balance: float = Field(ge=0, description="Solde du compte")
    NumOfProducts: int = Field(ge=1, description="Nombre de produits")
    HasCrCard: int = Field(ge=0, le=1, description="A une carte (0/1)")
    IsActiveMember: int = Field(ge=0, le=1, description="Membre actif (0/1)")
    EstimatedSalary: float = Field(ge=0, description="Salaire estimé")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "CreditScore": 600,
                    "Gender": "Female",
                    "Age": 45,
                    "Tenure": 3,
                    "Balance": 120000.0,
                    "NumOfProducts": 1,
                    "HasCrCard": 1,
                    "IsActiveMember": 0,
                    "EstimatedSalary": 50000.0,
                }
            ]
        }
    }


@app.get("/")
def accueil():
    """Vérifie que l'API fonctionne."""
    return {"message": "API churn opérationnelle. Voir /docs."}


@app.post("/predict")
def predict(client: Client):
    """Prédit le churn d'un client.

    Args:
        client (Client): caractéristiques du client (JSON).

    Returns:
        dict: prediction (0 = reste, 1 = part), label et probabilité de départ.

    Raises:
        HTTPException: 503 si le modèle manque, 500 si la prédiction échoue.
    """
    model = get_model()
    try:
        donnees = client.model_dump()
        donnees["Gender"] = CODE_GENRE[donnees["Gender"]]
        X = pd.DataFrame([donnees], columns=COLONNES)
        prediction = int(predict_model(model, X)[0])
        proba_depart = float(model.predict_proba(X)[0][1])
    except Exception as erreur:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {erreur}")
    return {
        "prediction": prediction,
        "label": "part" if prediction == 1 else "reste",
        "probability": round(proba_depart, 4),
    }
