import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "amount",
    "previous_transaction_count",
    "avg_transaction_amount",
    "otp_attempts",
    "failed_otp_attempts",
    "time_since_last_txn",
    "transaction_hour",
    "is_night",
    "location_risk",
    "rapid_txn_flag",
    "amount_risk",
    "otp_risk",
    "international_risk",
    "device_risk",
]

CATEGORICAL_FEATURES = [
    "merchant_name",
    "location",
    "device_type",
    "transaction_type",
]


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["transaction_time"])
    return df


def build_preprocessing_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=["transaction_id", "user_id", "transaction_time", "is_fraud"])
    y = df["is_fraud"].astype(int)
    return X, y
