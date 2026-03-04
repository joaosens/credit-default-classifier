import pandas as pd
import joblib
import logging
import os

from logger_config import setup_logging
from feature_engineering import build_features
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "application_train.csv")
PREV_PATH = os.path.join(BASE_DIR, "data", "previous_application.csv")
INST_PATH = os.path.join(BASE_DIR, "data", "installments_payments.csv")
BUR_PATH = os.path.join(BASE_DIR, "data", "bureau.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

def train():

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup_logging(os.path.join(BASE_DIR,"logs", "train.log"))
    logging.info("Starting training process")
    df = pd.read_csv(TRAIN_PATH)

    df = build_features(
        df_base = df,
        prev_path = PREV_PATH,
        inst_path = INST_PATH,
        bur_path = BUR_PATH
        )
    
    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X_train.select_dtypes(include=["object"]).columns
    preprocessor = ColumnTransformer(
        transformers=[
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ])
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingClassifier(random_state=42))
        ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)

    joblib.dump(pipeline, MODEL_PATH)

    logging.info(f"Validation ROC-AUC: {auc:.4f}")
    logging.info("Model saved successfully.")

    

if __name__ == "__main__": 
    train()
