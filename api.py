import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tensorflow import keras

app = FastAPI(
    title="Student Performance Risk Predictor API",
    description="REST API serving a Keras ANN model for 3-class student performance classification.",
    version="1.0.0",
)

CLASS_NAMES = ["Low", "Medium", "High"]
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

model = keras.models.load_model("models/student_performance.keras")
scaler = joblib.load("models/scaler.joblib")


class StudentInput(BaseModel):
    age: int = Field(..., ge=15, le=40, example=20)
    attendance_pct: float = Field(..., ge=0.0, le=100.0, example=82.0)
    study_hours_per_week: float = Field(..., ge=0.0, le=80.0, example=18.5)
    previous_score: float = Field(..., ge=0.0, le=100.0, example=71.0)
    assignment_completion_pct: float = Field(..., ge=0.0, le=100.0, example=80.0)
    internal_assessment_score: float = Field(..., ge=0.0, le=100.0, example=68.0)
    participation_score: float = Field(..., ge=1.0, le=10.0, example=7.0)
    sleep_hours_per_day: float = Field(..., ge=0.0, le=24.0, example=7.0)
    extracurricular_hours_per_week: float = Field(..., ge=0.0, le=60.0, example=4.0)
    failed_subjects: int = Field(..., ge=0, le=15, example=0)


@app.get("/")
def health_check():
    return {"status": "healthy", "model": "student_performance_ann"}


@app.post("/predict")
def predict_performance(student: StudentInput):
    input_df = pd.DataFrame([student.model_dump()])[FEATURE_COLS]
    scaled_input = scaler.transform(input_df)
    probs = model.predict(scaled_input, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100, 2)

    return {
        "predicted_performance": predicted_class,
        "prediction_probability_pct": confidence,
        "class_probabilities": {
            CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(len(CLASS_NAMES))
        },
    }
