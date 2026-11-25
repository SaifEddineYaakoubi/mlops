"""Pipeline ML modulaire pour la prédiction du churn bancaire.

Ce module regroupe les étapes du notebook customer_churn.ipynb
sous forme de fonctions réutilisables :
    prepare_data  -> evaluate_model -> save_model / load_model
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Colonnes inutiles pour la prédiction (identifiants, nom, pays)
COLONNES_A_SUPPRIMER = ["RowNumber", "CustomerId", "Surname", "Geography"]
COLONNE_CIBLE = "Exited"


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV, prétraite les données et sépare train/test.

    Args:
        csv_path (str): chemin du fichier CSV (ex: "Churn_Modelling.csv").
        test_size (float): proportion des données réservée au test.
        random_state (int): graine pour obtenir toujours le même découpage.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # 1) Chargement
    df = pd.read_csv(csv_path)

    # 2) Vérifications de base (entrées/sorties : bonne pratique du TP)
    if COLONNE_CIBLE not in df.columns:
        raise ValueError(f"Colonne cible '{COLONNE_CIBLE}' absente du fichier.")
    if df.isna().any().any():
        df = df.dropna()
    df = df.drop_duplicates()

    # 3) Encodage de Gender (Female/Male -> 0/1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # 4) Suppression des colonnes inutiles
    df = df.drop(columns=COLONNES_A_SUPPRIMER)

    # 5) Séparation variables (X) / cible (y)
    X = df.drop(columns=[COLONNE_CIBLE])
    y = df[COLONNE_CIBLE]

    # 6) Découpage train / test
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier.

    Args:
        X_train (DataFrame): variables d'entraînement.
        y_train (Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres de la forêt.
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: le modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle sur le jeu de test.

    Args:
        model: modèle déjà entraîné.
        X_test (DataFrame): variables de test.
        y_test (Series): vraies valeurs de la cible.

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification.
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné sur disque avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): fichier de destination.
    """
    joblib.dump(model, path)


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): fichier du modèle.

    Returns:
        Le modèle chargé.
    """
    return joblib.load(path)


def predict_model(model, X):
    """Prédit si les clients quittent la banque (1) ou restent (0).

    Args:
        model: modèle déjà entraîné.
        X (DataFrame): variables des clients, mêmes colonnes que
            celles renvoyées par prepare_data().

    Returns:
        ndarray: une prédiction (0 ou 1) par ligne de X.
    """
    return model.predict(X)
