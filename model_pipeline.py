from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# Dossier où se trouve ce fichier (le dossier du projet)
BASE_DIR = Path(__file__).resolve().parent

# Noms des fichiers, définis une seule fois
DATA_FILE = "Churn_Modelling.csv"
MODEL_FILE = "model.joblib"
SCALER_FILE = "scaler.joblib"


def get_path(filename):
    """Retourne le chemin absolu d'un fichier du projet.

    Args:
        filename (str): nom du fichier (ex. 'model.joblib').

    Returns:
        str: chemin absolu, indépendant du dossier de lancement.
    """
    return str(BASE_DIR / filename)


def prepare_data(data_path=None):
    """Charge, nettoie et normalise les données de churn.

    Supprime Surname et Geography, encode Gender, sépare en
    train/test (80/20), normalise avec StandardScaler ajusté sur
    le train uniquement, et sauvegarde le scaler.

    Args:
        data_path (str, optional): chemin du CSV. Par défaut, le CSV du projet.

    Returns:
        tuple: x_train, x_test (np.ndarray normalisés, 9 colonnes),
        y_train, y_test (pd.Series de 0/1).
    """
    data_path = data_path or get_path(DATA_FILE)
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train.values)
    x_test_scaled = scaler.transform(x_test.values)
    joblib.dump(scaler, get_path(SCALER_FILE))
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForest de 100 arbres.

    Args:
        x_train (np.ndarray): caractéristiques d'entraînement normalisées.
        y_train (pd.Series): étiquettes (0 = reste, 1 = part).

    Returns:
        RandomForestClassifier: le modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test et affiche l'accuracy.

    Args:
        model: modèle scikit-learn entraîné.
        x_test (np.ndarray): caractéristiques de test normalisées.
        y_test (pd.Series): étiquettes réelles.

    Returns:
        float: accuracy, entre 0 et 1.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path=None):
    """Sauvegarde le modèle sur disque avec joblib.

    Args:
        model: modèle à sauvegarder.
        model_path (str, optional): chemin de sortie. Par défaut, model.joblib du projet.
    """
    model_path = model_path or get_path(MODEL_FILE)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path=None):
    """Charge un modèle sauvegardé avec joblib.

    Args:
        model_path (str, optional): chemin du modèle. Par défaut, model.joblib du projet.

    Returns:
        Le modèle chargé.
    """
    model_path = model_path or get_path(MODEL_FILE)
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path=None, scaler_path=None):
    """Prédit le churn de nouveaux clients.

    Args:
        features (list | np.ndarray): une ligne par client, 9 valeurs brutes
            dans l'ordre CreditScore, Gender, Age, Tenure, Balance,
            NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.
        model_path (str, optional): chemin du modèle.
        scaler_path (str, optional): chemin du scaler.

    Returns:
        np.ndarray: 0 (le client reste) ou 1 (le client part), par client.
    """
    model = joblib.load(model_path or get_path(MODEL_FILE))
    scaler = joblib.load(scaler_path or get_path(SCALER_FILE))
    return model.predict(scaler.transform(features))
