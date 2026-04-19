import io
import joblib
import pandas as pd
from pathlib import Path
from src.feature_engineering import add_risk_score, add_time_and_risk_features
from src.preprocessing import split_features_target

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def load_models(model_dir: str = None):
    if model_dir is None:
        model_dir = MODEL_DIR
    else:
        model_dir = Path(model_dir)
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    lr_model = joblib.load(model_dir / "logistic_regression_model.joblib")
    svm_model = joblib.load(model_dir / "svm_model.joblib")
    return preprocessor, lr_model, svm_model


def prepare_input(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = add_time_and_risk_features(df)
    df = add_risk_score(df)
    X, _ = split_features_target(df.assign(is_fraud=0))
    return X, df


def predict_transaction(input_data: dict, model_name: str = "Logistic Regression") -> dict:
    preprocessor, lr_model, svm_model = load_models()
    model = lr_model if model_name == "Logistic Regression" else svm_model
    df = pd.DataFrame([input_data])
    df["transaction_time"] = pd.to_datetime(df["transaction_time"])
    X, df_prep = prepare_input(df)
    X_prepared = preprocessor.transform(X)
    proba = model.predict_proba(X_prepared)[0, 1]
    pred = int(proba >= 0.5)
    risk_score = int(df_prep["fraud_risk_score"].iloc[0])
    return {
        "is_fraud": pred,
        "probability": float(proba),
        "fraud_risk_score": risk_score,
    }


def predict_bulk(csv_bytes: bytes, model_name: str = "Logistic Regression") -> pd.DataFrame:
    preprocessor, lr_model, svm_model = load_models()
    model = lr_model if model_name == "Logistic Regression" else svm_model
    df = pd.read_csv(io.BytesIO(csv_bytes), parse_dates=["transaction_time"])
    df = add_time_and_risk_features(df)
    df = add_risk_score(df)
    X, _ = split_features_target(df.assign(is_fraud=0))
    X_prepared = preprocessor.transform(X)
    df["predicted_probability"] = model.predict_proba(X_prepared)[:, 1]
    df["predicted_is_fraud"] = (df["predicted_probability"] >= 0.5).astype(int)
    return df


if __name__ == "__main__":
    from datetime import datetime

    test_transaction = {
        "transaction_id": "TXN0000001",
        "user_id": 123,
        "amount": 5600.0,
        "merchant_name": "PayMart",
        "transaction_time": datetime.now(),
        "location": "Mumbai",
        "device_type": "mobile",
        "transaction_type": "P2M",
        "is_international": 0,
        "previous_transaction_count": 2,
        "avg_transaction_amount": 900.0,
        "otp_attempts": 1,
        "failed_otp_attempts": 0,
        "time_since_last_txn": 90,
    }
    print(predict_transaction(test_transaction))
