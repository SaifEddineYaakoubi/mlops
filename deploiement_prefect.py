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
    api_flow,
    code_flow,
    dynamic_flow,
    evaluate_flow,
    format_flow,
    install_flow,
    predict_flow,
    static_flow,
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
        format_flow.to_deployment(
            name="ml-pipeline-format", tags=["code", "format", "mlops"]
        ),
        static_flow.to_deployment(
            name="ml-pipeline-static", tags=["code", "static", "mlops"]
        ),
        dynamic_flow.to_deployment(
            name="ml-pipeline-dynamic", tags=["code", "dynamic", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        # API FastAPI : flow qui reste actif tant que l'API tourne
        # (à arrêter depuis l'interface : Cancel sur le run)
        api_flow.to_deployment(
            name="ml-pipeline-api", tags=["api", "serving", "mlops"]
        ),
    ]
    serve(*deployments)


if __name__ == "__main__":
    main()
