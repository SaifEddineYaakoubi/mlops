"""Pipeline Prefect : orchestration des étapes du projet churn.

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (ou entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code         (format + static + dynamic)
    python pipeline_prefect.py --flow format       (formatage : black)
    python pipeline_prefect.py --flow static       (tests statiques : flake8, bandit)
    python pipeline_prefect.py --flow dynamic      (tests dynamiques : pytest)
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow api          (lance l'API FastAPI)
"""

import argparse
import os
import subprocess
import sys

from prefect import flow, get_run_logger, task

from main import DATA_PATH, MODEL_PATH, afficher_resultats
from model_pipeline import (
    evaluate_model,
    load_model,
    predict_model,
    prepare_data,
    save_model,
    train_model,
)

# Les outils de qualité ne doivent viser que NOS fichiers (consigne du TP),
# sinon ils scannent tout le venv et prennent énormément de temps.
FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
FICHIERS_TESTS = ["test_model_pipeline.py", "test_app.py"]
API_HOST = "127.0.0.1"
API_PORT = 8000


def executer(commande):
    """Lance une commande système et lève une erreur si elle échoue.

    Args:
        commande (list): commande et arguments, ex: ["black", "main.py"].

    Returns:
        str: sortie standard de la commande.
    """
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(commande))
    resultat = subprocess.run(commande, capture_output=True, text=True)
    sortie = (resultat.stdout + resultat.stderr).strip()
    if sortie:
        logger.info("\n%s", sortie)
    if resultat.returncode != 0:
        raise RuntimeError(f"Échec ({resultat.returncode}) : {commande[2]}")
    return sortie


# ---------------------------------------------------------------- TASKS ----
@task(name="Récupérer le projet (git pull)")
def fetch_project():
    """Met à jour le projet depuis le dépôt Git distant (étape 06).

    Étape non bloquante : si le dossier n'est pas un dépôt Git, ou si
    le pull échoue, on prévient et le pipeline continue.
    """
    logger = get_run_logger()
    if not os.path.isdir(".git"):
        logger.warning("Pas de dépôt Git ici : récupération ignorée.")
        return
    resultat = subprocess.run(
        ["git", "pull", "--ff-only"], capture_output=True, text=True
    )
    if resultat.returncode == 0:
        logger.info(resultat.stdout.strip())
    else:
        logger.warning("git pull impossible : %s", resultat.stderr.strip())


@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les paquets listés dans requirements.txt."""
    executer([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    """Formate automatiquement nos 3 fichiers avec black."""
    executer([sys.executable, "-m", "black"] + FICHIERS)


@task(name="Qualité du code (flake8)")
def code_quality():
    """Vérifie le style et les erreurs avec flake8 (lignes de 88 max)."""
    executer([sys.executable, "-m", "flake8", "--max-line-length=88"] + FICHIERS)


@task(name="Sécurité du code (bandit)")
def code_security():
    """Cherche des failles avec bandit (sévérité moyenne et plus)."""
    executer([sys.executable, "-m", "bandit", "-q", "-ll"] + FICHIERS)


@task(name="Tests unitaires (pytest)")
def run_unit_tests():
    """Exécute les tests unitaires du pipeline avec pytest."""
    executer([sys.executable, "-m", "pytest", "-q"] + FICHIERS_TESTS)


@task(name="Préparation des données")
def prepare_data_task():
    """Appelle prepare_data() et retourne X_train, X_test, y_train, y_test."""
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    """Appelle train_model() et retourne le modèle entraîné."""
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    """Appelle save_model() pour écrire le modèle sur disque."""
    save_model(model, MODEL_PATH)
    get_run_logger().info("Modèle sauvegardé dans %s", MODEL_PATH)


@task(name="Charger le modèle")
def load_model_task():
    """Appelle load_model() et retourne le modèle."""
    return load_model(MODEL_PATH)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    """Appelle evaluate_model() et affiche les métriques."""
    resultats = evaluate_model(model, X_test, y_test)
    afficher_resultats(resultats)
    return resultats


@task(name="Prédiction")
def predict_task(model, X_test, y_test, n=5):
    """Prédit pour n clients du jeu de test et compare à la réalité."""
    echantillon = X_test.head(n)
    predictions = predict_model(model, echantillon)
    for i, (pred, reel) in enumerate(zip(predictions, y_test.head(n)), 1):
        print(f"Client {i} : prédit={pred}  réel={reel}")
    return predictions


@task(name="Vérifier le modèle")
def check_model():
    """Indique si le modèle sauvegardé existe sur le disque."""
    existe = os.path.exists(MODEL_PATH)
    logger = get_run_logger()
    if existe:
        logger.info("Modèle trouvé : %s", MODEL_PATH)
    else:
        logger.warning("Modèle absent : %s, il faut l'entraîner.", MODEL_PATH)
    return existe


@task(name="Lancer l'API (FastAPI)")
def start_api():
    """Démarre l'API avec uvicorn. Bloquant : Ctrl+C pour arrêter."""
    logger = get_run_logger()
    logger.info("API : http://%s:%s/docs (Ctrl+C pour arrêter)", API_HOST, API_PORT)
    commande = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        API_HOST,
        "--port",
        str(API_PORT),
    ]
    processus = subprocess.Popen(commande)
    try:
        processus.wait()
    except KeyboardInterrupt:
        logger.info("API arrêtée.")
    finally:
        # Quoi qu'il arrive (Ctrl+C, annulation depuis l'UI), on ne laisse
        # jamais uvicorn tourner en arrière-plan.
        if processus.poll() is None:
            processus.terminate()
            try:
                processus.wait(timeout=10)
            except subprocess.TimeoutExpired:
                processus.kill()


# ---------------------------------------------------------------- FLOWS ----
@flow(name="install", log_prints=True)
def install_flow():
    """Flow : installation des dépendances seulement."""
    install_dependencies()


@flow(name="format", log_prints=True)
def format_flow():
    """Flow : formatage du code (black)."""
    format_code()


@flow(name="static", log_prints=True)
def static_flow():
    """Flow : tests statiques, le code n'est pas exécuté (flake8, bandit)."""
    code_quality()
    code_security()


@flow(name="dynamic", log_prints=True)
def dynamic_flow():
    """Flow : tests dynamiques, le code est exécuté (pytest)."""
    run_unit_tests()


@flow(name="code", log_prints=True)
def code_flow():
    """Flow : formatage, qualité, sécurité puis tests unitaires."""
    format_code()
    code_quality()
    code_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Flow : préparation des données, entraînement, sauvegarde.

    La sauvegarde est incluse pour que le flow evaluate puisse ensuite
    recharger le modèle.
    """
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Flow : chargement du modèle et évaluation.

    Les données de test sont nécessaires pour évaluer : on les prépare
    donc d'abord.
    """
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="predict", log_prints=True)
def predict_flow():
    """Flow : chargement du modèle et prédiction sur quelques clients."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    predict_task(model, X_test, y_test)


@flow(name="api", log_prints=True)
def api_flow():
    """Flow : vérifie le modèle (l'entraîne s'il manque) puis lance l'API."""
    if not check_model():
        train_flow()
    start_api()


@flow(name="all", log_prints=True)
def all_flow():
    """Flow complet : projet -> dépendances -> code -> données -> modèle.

    Ordre : on évalue le modèle AVANT de le sauvegarder.
    """
    fetch_project()
    install_dependencies()
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    evaluate_model_task(model, X_test, y_test)
    save_model_task(model)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "format": format_flow,
    "static": static_flow,
    "dynamic": dynamic_flow,
    "install": install_flow,
    "api": api_flow,
}


def main():
    """Lit l'argument --flow et lance le flow correspondant."""
    parser = argparse.ArgumentParser(description="Pipeline Prefect - churn")
    parser.add_argument("--flow", required=True, choices=sorted(FLOWS))
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
