import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

DATA_PATH = os.path.join("data", "student_data.csv")
MODELS_DIR = "models"
REPORTS_DIR = "reports"

FEATURE_COLS = [
    "age",
    "attendance_pct",
    "study_hours_per_week",
    "previous_score",
    "assignment_completion_pct",
    "internal_assessment_score",
    "participation_score",
    "sleep_hours_per_day",
    "extracurricular_hours_per_week",
    "failed_subjects",
]
TARGET_COL = "performance_category"
CLASS_NAMES = ["Low", "Medium", "High"]
LABEL_MAP = {"Low": 0, "Medium": 1, "High": 2}


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset Shape: {df.shape}")
    print("Missing Values:\n", df.isnull().sum())
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    print("\nClass Distribution:\n", df[TARGET_COL].value_counts())

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].map(LABEL_MAP).values

    # Stratified 70% Train / 15% Validation / 15% Test split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.17647, random_state=42, stratify=y_train_full
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Baseline Model: Logistic Regression
    baseline_model = LogisticRegression(max_iter=1000, random_state=42)
    baseline_model.fit(X_train_scaled, y_train)
    y_pred_lr = baseline_model.predict(X_test_scaled)

    print("\n=== Baseline Model: Logistic Regression ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred_lr):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_lr, average='macro'):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred_lr, average='macro'):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred_lr, average='macro'):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

    # Feed-Forward ANN Architecture
    ann_model = keras.Sequential(
        [
            layers.Input(shape=(len(FEATURE_COLS),), name="input_features"),
            layers.Dense(64, activation="relu", name="dense_relu_1"),
            layers.Dense(32, activation="relu", name="dense_relu_2"),
            layers.Dense(3, activation="softmax", name="output_softmax"),
        ],
        name="student_performance_ann",
    )

    ann_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    ann_model.summary()

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    history = ann_model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=60,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=1,
    )

    # Evaluate ANN on unseen test data
    y_prob_ann = ann_model.predict(X_test_scaled, verbose=0)
    y_pred_ann = np.argmax(y_prob_ann, axis=1)

    print("\n=== ANN Model Evaluation (Test Set) ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred_ann):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_ann, average='macro'):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred_ann, average='macro'):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred_ann, average='macro'):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred_ann, target_names=CLASS_NAMES))

    cm_ann = confusion_matrix(y_test, y_pred_ann)
    print("Confusion Matrix:\n", cm_ann)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ann_model.save(os.path.join(MODELS_DIR, "student_performance.keras"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    print("Saved trained ANN model and scaler to models/")


if __name__ == "__main__":
    main()
