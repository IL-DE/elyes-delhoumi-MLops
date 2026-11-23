"""Tests unitaires de base pour model_pipeline.py."""

from model_pipeline import prepare_data, train_model


def test_prepare_data_shapes():
    x_train, x_test, y_train, y_test = prepare_data()
    assert x_train.shape[0] == len(y_train)
    assert x_test.shape[0] == len(y_test)
    assert x_train.shape[1] == x_test.shape[1] == 9


def test_train_model_predicts_binary():
    x_train, x_test, y_train, _ = prepare_data()
    model = train_model(x_train, y_train)
    preds = model.predict(x_test)
    assert set(preds).issubset({0, 1})
