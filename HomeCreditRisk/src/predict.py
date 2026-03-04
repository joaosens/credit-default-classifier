import pandas as pd
import joblib
import argparse
import logging
import os
from feature_engineering import build_features
from logger_config import setup_logging

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(BASE_DIR, "data", "application_test.csv")
PREV_PATH = os.path.join(BASE_DIR, "data", "previous_application.csv")
INST_PATH = os.path.join(BASE_DIR, "data", "installments_payments.csv")
BUR_PATH = os.path.join(BASE_DIR, "data", "bureau.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

def predict(input_path, output_path):

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup_logging(os.path.join(BASE_DIR,"logs", "predict.log"))
    logging.info("Starting prediction")

    model = joblib.load(MODEL_PATH)

    df_test = pd.read_csv(input_path)

    df_test = build_features(
        df_test,
        prev_path = PREV_PATH,
        inst_path = INST_PATH,
        bur_path = BUR_PATH
        )
    
    X_test = df_test.drop(columns="SK_ID_CURR")
    ids = df_test["SK_ID_CURR"]

    preds = model.predict_proba(X_test)[:, 1]

    submission = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": preds.round(2)
        })
    submission.to_csv(output_path, index=False)

    logging.info(f"Predictions saved to {output_path}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    predict(args.input, args.output)