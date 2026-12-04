# Credit Default Classifier

## Overview

The **Credit Default Classifier** is an end-to-end machine learning system designed to assess credit risk and predict the probability of loan defaults. Addressing the challenge of high-cardinality financial records and complex customer behaviors, the solution transforms multi-source transactional and bureau datasets into client-level behavioral features, trains an optimized gradient boosting estimator, and serves real-time risk scores through a FastAPI REST endpoint.

## Tech Stack

- **Language:** Python 3.10+
- **Model Training & Evaluation:** Scikit-Learn (`HistGradientBoostingClassifier`, `ColumnTransformer`, `Pipeline`), NumPy, Pandas
- **Model Artifacts:** Joblib
- **Inference & API:** FastAPI, Uvicorn
- **Logging & Infrastructure:** Built-in Python logging module with persistent file-based audit trails

## Key Architectural Components

1. **Feature Engineering Pipeline (`src/feature_engineering.py`)**:
   - Aggregates multi-table relational data (`bureau.csv`, `previous_application.csv`, `installments_payments.csv`) to applicant level (`SK_ID_CURR`).
   - Synthesizes risk-indicative metrics: historical contract refusal ratios, repayment delay durations, payment shortfalls, and active debt exposure ratios.
2. **Model Training Pipeline (`src/train_model.py`)**:
   - Handles high-dimensional numerical and categorical data via modular imputation and encoding strategies.
   - Uses `HistGradientBoostingClassifier` to optimize for ROC-AUC on imbalanced default targets, offering superior handling of non-linear interactions compared to baseline logistic regressions.
3. **Batch Inference Engine (`src/predict.py`)**:
   - CLI utility parsing structured CSV batches and writing evaluated default probabilities formatted for downstream risk underwriting pipelines.
4. **Real-time Inference Service (`src/api.py`)**:
   - Exposes a REST API (`POST /predict`) that enriches incoming applicant payloads against historical transactional sources on the fly and returns predicted default probabilities.

## Setup and Installation

### Prerequisites

- Python 3.10 or higher
- Structured Home Credit-style datasets in `./data/`

### Installation

1. Clone the repository and navigate into the root directory:
   ```bash
   git clone https://github.com/your-username/credit-default-classifier.git
   cd credit-default-classifier
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install fastapi uvicorn scikit-learn pandas joblib
   ```

### Training the Model

To build features and train the classifier:
```bash
python src/train_model.py
```
Serialized model artifacts are stored in `models/model.pkl`.

### Running the Inference API

Launch the FastAPI application with Uvicorn:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### Sample Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "SK_ID_CURR": 100002,
           "AMT_INCOME_TOTAL": 202500.0,
           "AMT_CREDIT": 406597.5,
           "NAME_CONTRACT_TYPE": "Cash loans",
           "CODE_GENDER": "M"
         }'
```

**Response:**
```json
{
  "default_probability": 0.1843
}
```