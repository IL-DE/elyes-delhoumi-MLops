"""Pipeline Prefect : automatisation des étapes du projet ML."""

import argparse
import os
import shutil
import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Seuls les fichiers du projet sont analysés (on évite venv/)
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]

REPO_URL = "https://github.com/IL-DE/elyes-delhoumi-MLops.git"

# Écoute sur toutes les interfaces : accès depuis Windows (développement local)
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"

# Fichiers produits par le pipeline, supprimés par le flow clean
GENERATED_FILES = ["model.joblib", "scaler.joblib"]


def run(cmd):
    """Exécute une commande shell et affiche sa sortie."""
    print("$", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, capture_output=True, text=True, check=False
    )
    print(result.stdout, result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")
    return result


# ---------- Tasks : récupération, dépendances et suivi du code ----------
@task(name="Récupérer le projet (git)")
def fetch_project():
    if os.path.isdir(".git"):
        run(["git", "pull", "--ff-only", "origin", "main"])
    else:
        run(["git", "clone", REPO_URL, "project_repo"])


@task(name="Installer les dépendances")
def install_dependencies():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run([sys.executable, "-m", "black", "-q", *FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    run([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires (pytest)")
def run_tests():
    run([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ---------- Tasks : données et modèle ----------
@task(name="Préparation des données")
def prepare_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarder le modèle")
def save_task(model):
    save_model(model)


@task(name="Charger le modèle")
def load_task():
    return load_model()


@task(name="Évaluer le modèle")
def evaluate_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task():
    sample = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]
    prediction = predict(sample)
    print("Prediction (1 = quitte la banque, 0 = reste):", prediction)
    return prediction


@task(name="Nettoyage des fichiers générés")
def clean_task():
    for path in GENERATED_FILES:
        if os.path.exists(path):
            os.remove(path)
            print(f"Supprimé : {path}")
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(folder, ignore_errors=True)


@task(name="Lancer l'API (uvicorn)")
def start_api():
    run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            API_HOST,
            "--port",
            API_PORT,
        ]
    )


# ---------- Flows ----------
@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    """Préparation des données et entraînement du modèle."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle et évaluation."""
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    return evaluate_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Prédiction avec le modèle sauvegardé."""
    return predict_task()


@flow(name="clean")
def clean_flow():
    """Suppression des fichiers générés (modèle, scaler, caches)."""
    clean_task()


@flow(name="all")
def all_flow():
    """Pipeline complet : récupération, dépendances, code, données, modèle."""
    fetch_project()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)


@flow(name="api")
def api_flow():
    """Démarre l'API FastAPI (reste actif jusqu'à Ctrl+C)."""
    start_api()


# ---------- Lancement en ligne de commande ----------
FLOWS = {
    "all": all_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "clean": clean_flow,
    "api": api_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
