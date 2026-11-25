"""Tests unitaires de model_pipeline.py (exécutés avec pytest)."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def csv_path(tmp_path):
    """Crée un petit CSV factice avec les mêmes colonnes que le vrai."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": rng.integers(10**7, 10**8, n),
            "Surname": ["Nom"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Female", "Male"], n),
            "Age": rng.integers(18, 90, n),
            "Tenure": rng.integers(0, 11, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 5, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(1000, 200000, n),
            "Exited": rng.integers(0, 2, n),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes(csv_path):
    """Le découpage 80/20 donne 160 lignes de train, 40 de test, 9 colonnes."""
    X_train, X_test, y_train, y_test = prepare_data(csv_path)
    assert X_train.shape == (160, 9)
    assert X_test.shape == (40, 9)
    assert len(y_train) == 160
    assert "Exited" not in X_train.columns
    assert "Geography" not in X_train.columns


def test_prepare_data_missing_target(tmp_path):
    """Un CSV sans colonne cible doit lever une erreur claire."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Gender": ["Male"], "Age": [30]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare_data(str(path))


def test_train_evaluate_predict(csv_path):
    """Entraînement, évaluation et prédiction sont cohérents."""
    X_train, X_test, y_train, y_test = prepare_data(csv_path)
    model = train_model(X_train, y_train, n_estimators=10)

    resultats = evaluate_model(model, X_test, y_test)
    assert 0.0 <= resultats["accuracy"] <= 1.0
    assert resultats["confusion_matrix"].shape == (2, 2)

    predictions = predict_model(model, X_test)
    assert len(predictions) == len(X_test)
    assert set(predictions) <= {0, 1}


def test_save_and_load_model(csv_path, tmp_path):
    """Un modèle rechargé donne les mêmes prédictions que l'original."""
    X_train, X_test, y_train, _ = prepare_data(csv_path)
    model = train_model(X_train, y_train, n_estimators=10)

    chemin = str(tmp_path / "model.joblib")
    save_model(model, chemin)
    model_recharge = load_model(chemin)

    assert np.array_equal(model.predict(X_test), model_recharge.predict(X_test))
