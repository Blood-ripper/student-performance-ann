import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Student Performance Risk Predictor", page_icon="🎓", layout="centered")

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


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("models/student_performance.keras")
    scaler = joblib.load("models/scaler.joblib")
    return model, scaler


model, scaler = load_artifacts()

st.title("🎓 AI-Based Student Performance Risk Predictor")
st.write("Enter a student's academic and behavioral metrics to predict their expected performance category using our trained Keras ANN.")

with st.form("student_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=15, max_value=35, value=20, step=1)
        attendance_pct = st.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.5)
        study_hours_per_week = st.number_input("Study Hours / Week", min_value=0.0, max_value=60.0, value=18.5, step=0.5)
        previous_score = st.slider("Previous Exam Score", min_value=0.0, max_value=100.0, value=71.0, step=0.5)
        assignment_completion_pct = st.slider("Assignment Completion (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.5)
    with col2:
        internal_assessment_score = st.slider("Internal Assessment Score", min_value=0.0, max_value=100.0, value=68.0, step=0.5)
        participation_score = st.slider("Class Participation (1–10)", min_value=1.0, max_value=10.0, value=7.0, step=0.1)
        sleep_hours_per_day = st.number_input("Sleep Hours / Day", min_value=2.0, max_value=14.0, value=7.0, step=0.5)
        extracurricular_hours_per_week = st.number_input("Extracurricular Hours / Week", min_value=0.0, max_value=30.0, value=4.0, step=0.5)
        failed_subjects = st.number_input("Failed Subjects Count", min_value=0, max_value=10, value=0, step=1)

    submitted = st.form_submit_button("Predict Performance")

if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "attendance_pct": attendance_pct,
        "study_hours_per_week": study_hours_per_week,
        "previous_score": previous_score,
        "assignment_completion_pct": assignment_completion_pct,
        "internal_assessment_score": internal_assessment_score,
        "participation_score": participation_score,
        "sleep_hours_per_day": sleep_hours_per_day,
        "extracurricular_hours_per_week": extracurricular_hours_per_week,
        "failed_subjects": failed_subjects,
    }])[FEATURE_COLS]

    scaled_features = scaler.transform(input_df)
    probabilities = model.predict(scaled_features, verbose=0)[0]
    pred_idx = int(np.argmax(probabilities))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probabilities[pred_idx]) * 100

    st.divider()
    st.subheader(f"Predicted Performance: **{pred_label}**")
    st.metric(label="Prediction Probability", value=f"{confidence:.2f}%")

    prob_df = pd.DataFrame({
        "Performance Category": CLASS_NAMES,
        "Probability (%)": [round(float(p) * 100, 2) for p in probabilities]
    })
    st.bar_chart(prob_df.set_index("Performance Category"))
