import os
import joblib
import pandas as pd
from fastapi import FastAPI
from feature_engineering import build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
PREV_PATH = os.path.join(BASE_DIR, "data", "previous_application.csv")
INST_PATH = os.path.join(BASE_DIR, "data", "installments_payments.csv")
BUR_PATH = os.path.join(BASE_DIR, "data", "bureau.csv")

model = joblib.load(MODEL_PATH)

app = FastAPI()

@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    df = build_features(
        df_base=df,
        prev_path=PREV_PATH,
        inst_path=INST_PATH,
        bur_path=BUR_PATH
    )

    X = df.drop(columns=["SK_ID_CURR"])

    prob = model.predict_proba(X)[:, 1][0]

    return {"default_probability": float(prob)}