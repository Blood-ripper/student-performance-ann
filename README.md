# AI-Based Student Performance Risk Predictor (ANN)

A multi-class classification system built with **TensorFlow/Keras** that predicts whether a student's expected academic performance falls into **Low**, **Medium**, or **High**, complete with a **Streamlit** web application and a **FastAPI** JSON endpoint.

## Project Structure

```text
student-performance-ann/
├── data/
│   └── student_data.csv              # 15,000-row student performance dataset
├── notebooks/
│   └── ann_training.ipynb            # Executed Jupyter Notebook (EDA, Baseline, ANN, Evaluation)
├── models/
│   ├── student_performance.keras     # Pre-trained Keras ANN model
│   └── scaler.joblib                 # Fitted StandardScaler for consistent inference
├── reports/
│   ├── evaluation_report.md          # Metrics, baseline comparison & observations
│   └── ann_evaluation_plots.png      # Accuracy/loss curves & confusion matrix
├── train.py                          # Standalone training & artifact generation script
├── app.py                            # Interactive Streamlit prediction UI
├── api.py                            # FastAPI REST API endpoint returning JSON
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation & conceptual explanations
```

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Training (Optional — pre-trained artifacts are already saved in `models/`)
```bash
python train.py
# Or open the Jupyter Notebook:
jupyter notebook notebooks/ann_training.ipynb
```

### 3. Launch the Interactive Prediction Application (Streamlit)
```bash
streamlit run app.py
```

### 4. Launch the Prediction REST API (FastAPI)
```bash
uvicorn api:app --reload --port 8000
```

#### Test the `/predict` Endpoint
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 20,
    "attendance_pct": 82.0,
    "study_hours_per_week": 18.5,
    "previous_score": 71.0,
    "assignment_completion_pct": 80.0,
    "internal_assessment_score": 68.0,
    "participation_score": 7.0,
    "sleep_hours_per_day": 7.0,
    "extracurricular_hours_per_week": 4.0,
    "failed_subjects": 0
  }'
```

## Neural Network Concepts Explained

* **Perceptron vs. Multi-Layer ANN:** A single perceptron computes one linear hyperplane ($z = \mathbf{w}\cdot\mathbf{x} + b$) and can only separate linearly separable data. A Multi-Layer Artificial Neural Network (MLP) stacks hidden layers with non-linear activation functions, allowing it to combine features hierarchically and model complex decision boundaries.
* **Neurons, Weights, and Biases:** Each neuron computes a weighted sum of its inputs ($\sum w_i x_i + b$), where **weights** ($w_i$) control feature importance and **biases** ($b$) shift the activation threshold.
* **Activation Functions:**
  * **ReLU ($\max(0, z)$)** in hidden layers introduces non-linearity and prevents vanishing gradients for positive activations.
  * **Softmax** in the 3-neuron output layer transforms raw logits into class probabilities summing to $1.0$:
    $$\text{Softmax}(z_k) = \frac{e^{z_k}}{\sum_{j=1}^{3} e^{z_j}}$$
* **Why Feature Scaling Matters:** Input features have different scales (e.g., `failed_subjects` $0\text{--}5$ vs. `attendance_pct` $45\text{--}100$). `StandardScaler` ($\mu=0, \sigma=1$) prevents large-scale features from dominating gradient updates so `Adam` converges smoothly.
* **Forward Propagation & Backpropagation:** During forward propagation, standardized inputs flow through `Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(3, Softmax)` to produce class probabilities. `Sparse Categorical Cross-Entropy` measures prediction error against the true label, and backpropagation applies the chain rule backward through the layers so the `Adam` optimizer updates weights and biases to minimize loss.
* **Inference Workflow:** Saved artifacts (`models/student_performance.keras` and `models/scaler.joblib`) are loaded once at startup in `app.py` and `api.py`. New student records are scaled using the saved training parameters and passed forward through the network to return instant class predictions and probabilities without retraining.
