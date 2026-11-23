import os
import tempfile

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (prepare_data, train_model, evaluate_model,
                            save_model, load_model, predict)

# 1) prepare_data
x_train, x_test, y_train, y_test = prepare_data()
assert x_train.shape == (8000, 9), x_train.shape
assert x_test.shape == (2000, 9), x_test.shape
assert len(y_train) == 8000 and len(y_test) == 2000
assert abs(x_train.mean()) < 1e-6, "x_train doit être normalisé"
assert os.path.exists("scaler.joblib")
print("prepare_data OK")

# 2) train_model
model = train_model(x_train, y_train)
assert isinstance(model, RandomForestClassifier)
assert model.n_estimators == 100
assert len(model.predict(x_test)) == 2000
print("train_model OK")

# 3) evaluate_model
acc = evaluate_model(model, x_test, y_test)
assert 0.0 <= acc <= 1.0
assert abs(acc - 0.8555) < 0.01, acc
print("evaluate_model OK")

# 4) save_model / load_model (fichier temporaire, ne touche pas model.joblib)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "test_model.joblib")
    save_model(model, path)
    assert os.path.exists(path)
    loaded = load_model(path)
    assert np.array_equal(model.predict(x_test), loaded.predict(x_test))
print("save_model / load_model OK")

# 5) predict (nécessite model.joblib : lancez d'abord python3 main.py --train)
sample = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]
result = predict(sample)
assert len(result) == 1 and result[0] in (0, 1)
print("predict OK")

print("Toutes les fonctions sont validées.")
