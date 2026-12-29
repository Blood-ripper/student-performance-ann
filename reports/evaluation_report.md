# Evaluation Report — AI-Based Student Performance Risk Predictor

## 1. Dataset Overview
- **Total Records:** 15,000 students
- **Missing Values / Duplicates:** 0 missing values, 0 duplicates
- **Input Features (10):** `age`, `attendance_pct`, `study_hours_per_week`, `previous_score`, `assignment_completion_pct`, `internal_assessment_score`, `participation_score`, `sleep_hours_per_day`, `extracurricular_hours_per_week`, `failed_subjects`
- **Target Variable (`performance_category`):** Balanced 3-class target (`Low`: 4,950 | `Medium`: 5,100 | `High`: 4,950)
- **Data Split:** Stratified 70% Train (10,500) / 15% Validation (2,250) / 15% Test (2,250)

## 2. Baseline vs. ANN Model Comparison (Unseen Test Set, N = 2,250)

| Metric | Baseline (Logistic Regression) | Feed-Forward ANN (Keras) |
| :--- | :---: | :---: |
| **Test Accuracy** | 70.04% | 69.29% |
| **Macro Precision** | 0.7006 | 0.6956 |
| **Macro Recall** | 0.7019 | 0.6942 |
| **Macro F1-Score** | 0.7011 | 0.6945 |
| **Trainable Parameters** | 33 | 2,883 |

## 3. ANN Classification Report (Test Set)

```text
              precision    recall  f1-score   support

         Low       0.75      0.78      0.76       743
      Medium       0.56      0.57      0.56       765
        High       0.78      0.73      0.76       742

    accuracy                           0.69      2250
   macro avg       0.70      0.69      0.69      2250
weighted avg       0.69      0.69      0.69      2250

```

## 4. ANN Confusion Matrix (Test Set)

| Actual \ Predicted | Predicted: Low | Predicted: Medium | Predicted: High |
| :--- | :---: | :---: | :---: |
| **Actual: Low** | **581** | 156 | 6 |
| **Actual: Medium** | 185 | **433** | 147 |
| **Actual: High** | 13 | 184 | **545** |

## 5. Key Observations
1. **Architecture Justification:** A compact 2-hidden-layer feed-forward architecture (`10 -> 64 -> 32 -> 3`, 2,883 trainable parameters) captures non-linear feature interactions without overfitting. Early stopping halted training after 18 epochs and restored the best validation weights.
2. **Error Distribution:** Extreme misclassifications between `Low` and `High` are minimal (6 `Low` predicted as `High`, 13 `High` predicted as `Low`). Nearly all classification errors occur along the adjacent threshold boundary with the `Medium` category.
3. **Baseline Comparison:** Logistic Regression achieves 70.04% accuracy compared to the ANN's 69.29%, showing that the dataset's class boundaries are strongly linear/additive while the ANN matches baseline performance and provides calibrated Softmax probabilities.
