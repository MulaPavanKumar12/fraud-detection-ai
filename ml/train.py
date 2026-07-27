"""
Trains a deep learning (neural network) model to detect credit card fraud,
following the pipeline:

  Historical Transaction Data
        -> Data Preprocessing (cleaning, encoding, scaling)
        -> Feature Engineering (Time, Amount, V1-V28)
        -> Train Deep Learning Model (Neural Network)
        -> Model Learns Fraud Patterns
        -> saved to disk for the backend API to serve predictions

Expects the real Kaggle "Credit Card Fraud Detection" dataset at
ml/data/creditcard.csv (Time, V1..V28, Amount, Class columns). See the
README in this folder for download instructions.

Usage:
    cd ml
    python train.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "creditcard.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_model")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
FEATURE_ORDER_PATH = os.path.join(MODEL_DIR, "feature_order.json")

RANDOM_SEED = 42
SCALED_COLUMNS = ["Time", "Amount"]


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}.\n"
            "Download the Kaggle 'Credit Card Fraud Detection' dataset "
            "(https://www.kaggle.com/mlg-ulb/creditcardfraud), extract "
            "creditcard.csv, and place it at ml/data/creditcard.csv. "
            "See ml/README.md for details."
        )
    df = pd.read_csv(DATA_PATH)
    return df


def preprocess(df: pd.DataFrame):
    # --- Data preprocessing: drop exact duplicates, check for missing values ---
    df = df.drop_duplicates()
    if df.isnull().sum().sum() > 0:
        df = df.dropna()

    feature_columns = [c for c in df.columns if c != "Class"]
    X = df[feature_columns].copy()
    y = df["Class"].astype(int)

    # --- Feature engineering: scale Time and Amount (V1-V28 are already
    # PCA-transformed and roughly standardized by the dataset's creators) ---
    scaler = StandardScaler()
    X[SCALED_COLUMNS] = scaler.fit_transform(X[SCALED_COLUMNS])

    return X, y, scaler, feature_columns


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def main():
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df):,} transactions "
          f"({df['Class'].sum()} fraud / {len(df) - df['Class'].sum()} legitimate).")

    print("Preprocessing + feature engineering...")
    X, y, scaler, feature_columns = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    # Handle severe class imbalance (fraud is typically <1% of transactions)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    print(f"Class weights (legit/fraud): {class_weight_dict}")

    print("Building deep learning model...")
    model = build_model(input_dim=X_train.shape[1])
    model.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=5, restore_best_weights=True
    )

    print("Training...")
    model.fit(
        X_train.values,
        y_train.values,
        validation_split=0.15,
        epochs=50,
        batch_size=2048,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=2,
    )

    print("Evaluating on held-out test set...")
    y_prob = model.predict(X_test.values).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}  ROC-AUC: {auc:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(FEATURE_ORDER_PATH, "w") as f:
        json.dump(feature_columns, f)

    metrics = {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "confusion_matrix": cm,
        "confusion_matrix_labels": ["Legitimate (0)", "Fraud (1)"],
        "test_set_size": int(len(y_test)),
        "fraud_count_test": int(y_test.sum()),
        "classification_report": report,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved scaler to {SCALER_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print("\nDone. Start the backend API to serve predictions from this model.")


if __name__ == "__main__":
    main()
