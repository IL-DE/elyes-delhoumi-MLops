"""Déploiements Prefect : un déploiement par flow, avec sa planification.

Les planifications utilisent le fuseau Africa/Tunis (sinon Prefect utilise
l'UTC et les exécutions auraient lieu une heure plus tard).
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        # Planifiés
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TZ),  # chaque nuit à 2 h
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TZ),  # chaque lundi à 3 h
            tags=["training", "mlops"],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TZ),  # toutes les heures
            tags=["prediction", "mlops"],
        ),
        # Sans planification : lancement manuel (bouton Run ou prefect deployment run)
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(
            name="ml-pipeline-clean", tags=["maintenance", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
    )
