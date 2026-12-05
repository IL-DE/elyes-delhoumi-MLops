"""Pipeline ML pour la prédiction du churn (Churn_Modelling.csv).

Fonctions : prepare_data, train_model, evaluate_model, save_model,
load_model, predict.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Charge et prétraite les données.

    Étapes : suppression de Surname/Geography, encodage de Gender,
    suppression des valeurs manquantes, séparation X/y, split 80/20,
    normalisation (scaler ajusté sur le train uniquement, puis sauvegardé).

    Retourne : x_train_scaled, x_test_scaled, y_train, y_test
    """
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

    joblib.dump(scaler, scaler_path)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForestClassifier (100 arbres) et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test, affiche et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge et retourne un modèle sauvegardé avec joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(
    features,
    model_path="model.joblib",
    scaler_path="scaler.joblib",
    model=None,
    scaler=None,
):
    """Prédit le churn pour de nouvelles données brutes.

    `features` : tableau 2D avec les colonnes dans l'ordre
    [CreditScore, Gender, Age, Tenure, Balance, NumOfProducts,
     HasCrCard, IsActiveMember, EstimatedSalary].
    Les données sont normalisées avec le scaler sauvegardé avant la prédiction.
    `model` et `scaler` : objets déjà chargés (évite de relire les fichiers
    à chaque appel, utile pour l'API). Sinon, ils sont lus depuis le disque.
    """
    if model is None:
        model = joblib.load(model_path)
    if scaler is None:
        scaler = joblib.load(scaler_path)
    return model.predict(scaler.transform(features))
