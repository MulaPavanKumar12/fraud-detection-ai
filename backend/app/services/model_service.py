"""
Loads the deep learning fraud-detection model trained by ml/train.py and
serves predictions to the API routers. Designed to fail gracefully with a
clear message if the model hasn't been trained yet.
"""

import json
import os
from typing import List, Dict

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# Defaults to ../ml/saved_model relative to the project root (works for local
# dev where backend/ and ml/ are siblings). Override with SAVED_MODEL_DIR env
# var in Docker, where it's mounted as a volume instead (see docker-compose.yml).
SAVED_MODEL_DIR = os.getenv("SAVED_MODEL_DIR", os.path.join(BASE_DIR, "ml", "saved_model"))

MODEL_PATH = os.path.join(SAVED_MODEL_DIR, "fraud_model.h5")
SCALER_PATH = os.path.join(SAVED_MODEL_DIR, "scaler.joblib")
FEATURE_ORDER_PATH = os.path.join(SAVED_MODEL_DIR, "feature_order.json")
METRICS_PATH = os.path.join(SAVED_MODEL_DIR, "metrics.json")

SCALED_COLUMNS = ["Time", "Amount"]

_model = None
_scaler = None
_feature_order = None


class ModelNotTrainedError(Exception):
    pass


def _ensure_loaded():
    global _model, _scaler, _feature_order

    if _model is not None:
        return

    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(FEATURE_ORDER_PATH)):
        raise ModelNotTrainedError(
            "Model not found. Train it first by running: cd ml && python train.py "
            "(see ml/README.md for dataset setup)."
        )

    # Imported lazily so the API can start up and answer /health even before
    # tensorflow's larger startup cost is paid, and so a missing model doesn't
    # crash the whole app on boot.
    from tensorflow import keras

    _model = keras.models.load_model(MODEL_PATH)
    _scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_ORDER_PATH) as f:
        _feature_order = json.load(f)


def is_model_ready() -> bool:
    try:
        _ensure_loaded()
        return True
    except ModelNotTrainedError:
        return False


def get_metrics() -> Dict:
    if not os.path.exists(METRICS_PATH):
        raise ModelNotTrainedError("No metrics available yet - train the model first.")
    with open(METRICS_PATH) as f:
        return json.load(f)


def _prepare_dataframe(rows: List[Dict]) -> pd.DataFrame:
    _ensure_loaded()
    df = pd.DataFrame(rows)

    missing = [c for c in _feature_order if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[_feature_order].copy()
    df[SCALED_COLUMNS] = _scaler.transform(df[SCALED_COLUMNS])
    return df


def predict_batch(rows: List[Dict], threshold: float = 0.5) -> List[Dict]:
    """rows: list of dicts, each with Time, V1..V28, Amount (Class optional/ignored)."""
    _ensure_loaded()
    df = _prepare_dataframe(rows)
    probabilities = _model.predict(df.values, verbose=0).ravel()

    results = []
    for i, prob in enumerate(probabilities):
        results.append(
            {
                "row_index": i,
                "fraud_probability": round(float(prob), 6),
                "prediction": "Fraud" if prob >= threshold else "Legitimate",
            }
        )
    return results


def predict_single(transaction: Dict, threshold: float = 0.5) -> Dict:
    result = predict_batch([transaction], threshold=threshold)[0]
    del result["row_index"]
    return result


def feature_order() -> List[str]:
    _ensure_loaded()
    return _feature_order
