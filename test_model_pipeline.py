"""Tests unitaires de model_pipeline.py.

Pour chaque fonction : un cas normal et au moins un cas limite.
Les fichiers générés (scaler, modèle) sont écrits dans un dossier
temporaire (tmp_path) pour ne pas toucher aux fichiers du projet.
"""

import os

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "Churn_Modelling.csv")


class FakeModel:
    """Faux modèle qui renvoie toujours les mêmes prédictions."""

    def __init__(self, predictions):
        self.predictions = np.array(predictions)

    def predict(self, x):
        return self.predictions


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Données préparées une seule fois pour tous les tests du module."""
    scaler_path = tmp_path_factory.mktemp("scaler") / "scaler.joblib"
    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH, str(scaler_path))
    return x_train, x_test, y_train, y_test, str(scaler_path)


@pytest.fixture(scope="module")
def trained_model(prepared):
    x_train, _, y_train, _, _ = prepared
    return train_model(x_train, y_train)


# ---------- prepare_data ----------
def test_prepare_data_normal(prepared):
    x_train, x_test, y_train, y_test, scaler_path = prepared
    assert x_train.shape == (8000, 9)  # 80 % des 10 000 clients, 9 variables
    assert x_test.shape == (2000, 9)  # 20 % restants
    assert len(y_train) == 8000 and len(y_test) == 2000
    assert abs(x_train.mean()) < 1e-6  # données normalisées
    assert os.path.exists(scaler_path)  # le scaler est sauvegardé


def test_prepare_data_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(str(tmp_path / "absent.csv"), str(tmp_path / "s.joblib"))


def test_prepare_data_drops_missing_values(tmp_path):
    df = pd.read_csv(DATA_PATH).head(20)
    df["CreditScore"] = df["CreditScore"].astype(float)
    df.loc[0, "CreditScore"] = np.nan  # une ligne avec valeur manquante
    csv_path = tmp_path / "small.csv"
    df.to_csv(csv_path, index=False)
    x_train, x_test, _, _ = prepare_data(str(csv_path), str(tmp_path / "s.joblib"))
    assert len(x_train) + len(x_test) == 19  # la ligne incomplète est supprimée


# ---------- train_model ----------
def test_train_model_normal(prepared, trained_model):
    _, x_test, _, _, _ = prepared
    assert isinstance(trained_model, RandomForestClassifier)
    assert trained_model.n_estimators == 100
    assert len(trained_model.predict(x_test)) == len(x_test)


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 9)), np.empty((0,)))


def test_train_model_reproducible(prepared, trained_model):
    x_train, x_test, y_train, _, _ = prepared
    second = train_model(x_train, y_train)  # même random_state
    assert (trained_model.predict(x_test) == second.predict(x_test)).all()


# ---------- evaluate_model ----------
def test_evaluate_model_normal(prepared, trained_model):
    _, x_test, _, y_test, _ = prepared
    accuracy = evaluate_model(trained_model, x_test, y_test)
    assert 0.8 < accuracy <= 1.0  # le modèle fait mieux que le hasard


def test_evaluate_model_perfect_and_worst():
    y_true = np.array([0, 1, 1, 0])
    assert evaluate_model(FakeModel([0, 1, 1, 0]), None, y_true) == 1.0
    assert evaluate_model(FakeModel([1, 0, 0, 1]), None, y_true) == 0.0


def test_evaluate_model_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_model(FakeModel([0, 1]), None, np.array([0, 1, 1]))


# ---------- save_model ----------
def test_save_model_normal(trained_model, tmp_path):
    path = tmp_path / "model.joblib"
    save_model(trained_model, str(path))
    assert path.exists() and path.stat().st_size > 0


def test_save_model_missing_directory(trained_model, tmp_path):
    with pytest.raises(OSError):
        save_model(trained_model, str(tmp_path / "dossier_absent" / "m.joblib"))


# ---------- load_model ----------
def test_load_model_normal(prepared, trained_model, tmp_path):
    _, x_test, _, _, _ = prepared
    path = str(tmp_path / "model.joblib")
    save_model(trained_model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_test) == trained_model.predict(x_test)).all()


def test_load_model_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


# ---------- predict ----------
def test_predict_normal(prepared, trained_model, tmp_path):
    scaler_path = prepared[4]
    model_path = str(tmp_path / "model.joblib")
    save_model(trained_model, model_path)
    client = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]
    result = predict(client, model_path, scaler_path)
    assert len(result) == 1 and result[0] in (0, 1)


def test_predict_several_rows(prepared, trained_model, tmp_path):
    scaler_path = prepared[4]
    model_path = str(tmp_path / "model.joblib")
    save_model(trained_model, model_path)
    clients = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]] * 3
    assert len(predict(clients, model_path, scaler_path)) == 3


def test_predict_wrong_number_of_features(prepared, trained_model, tmp_path):
    scaler_path = prepared[4]
    model_path = str(tmp_path / "model.joblib")
    save_model(trained_model, model_path)
    with pytest.raises(ValueError):
        predict([[850, 0, 43]], model_path, scaler_path)  # 3 variables au lieu de 9


def test_predict_model_not_found(prepared, tmp_path):
    with pytest.raises(FileNotFoundError):
        predict([[1] * 9], str(tmp_path / "absent.joblib"), prepared[4])
