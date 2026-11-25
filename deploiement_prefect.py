"""Déploiement Prefect : planifie et sert les flows du projet.

Ce script reste actif : il joue le rôle de "worker" qui exécute les flows
quand le planning ou une commande l'ordonne.

Lancement (le serveur Prefect doit déjà tourner) :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)


def main():
    """Crée les déploiements et les sert."""
    deployments = [
        # Pipeline complet : tous les jours à 02h00 (heure de Tunis)
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),
            tags=["full-pipeline", "mlops"],
        ),
        # Les autres flows se lancent à la demande (prefect deployment run)
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict", tags=["prediction", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    ]
    serve(*deployments)


if __name__ == "__main__":
    main()
