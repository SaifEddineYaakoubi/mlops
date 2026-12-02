"""Tests unitaires de l'API FastAPI (app.py), exécutés avec pytest."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as app_module
from model_pipeline import train_model

CLIENT_VALIDE = {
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


@pytest.fixture
def client(monkeypatch):
    """Client de test avec un petit modèle entraîné sur données factices."""
    rng = np.random.default_rng(0)
    n = 100
    X = pd.DataFrame(
        {
            "CreditScore": rng.integers(350, 850, n),
            "Gender": rng.integers(0, 2, n),
            "Age": rng.integers(18, 90, n),
            "Tenure": rng.integers(0, 11, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 5, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(1000, 200000, n),
        }
    )
    y = rng.integers(0, 2, n)
    modele = train_model(X[app_module.COLONNES], y, n_estimators=10)
    monkeypatch.setattr(app_module, "_model", modele)
    return TestClient(app_module.app)


def test_accueil(client):
    """La route / répond 200."""
    reponse = client.get("/")
    assert reponse.status_code == 200


def test_predict_valide(client):
    """Un client valide renvoie une prédiction 0 ou 1 et une probabilité."""
    reponse = client.post("/predict", json=CLIENT_VALIDE)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["prediction"] in (0, 1)
    assert corps["label"] in ("reste", "part")
    assert 0.0 <= corps["probability"] <= 1.0


def test_predict_donnees_invalides(client):
    """Un âge impossible ou un genre inconnu est rejeté (422)."""
    assert client.post("/predict", json={**CLIENT_VALIDE, "Age": 5}).status_code == 422
    assert (
        client.post("/predict", json={**CLIENT_VALIDE, "Gender": "X"}).status_code
        == 422
    )


def test_predict_modele_absent(monkeypatch):
    """Sans fichier modèle, l'API répond 503 avec un message clair."""
    monkeypatch.setattr(app_module, "_model", None)
    monkeypatch.setattr(app_module, "MODEL_PATH", "inexistant.joblib")
    reponse = TestClient(app_module.app).post("/predict", json=CLIENT_VALIDE)
    assert reponse.status_code == 503
