import io
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from src.feature_engineering import add_risk_score, add_time_and_risk_features
from src.preprocessing import split_features_target

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

EXPECTED_COLUMNS = [
    "transaction_id",
    "user_id",
    "amount",
    "merchant_name",
    "transaction_time",
    "location",
    "device_type",
    "transaction_type",
    "is_international",
    "previous_transaction_count",
    "avg_transaction_amount",
    "otp_attempts",
    "failed_otp_attempts",
    "time_since_last_txn",
]

COLUMN_ALIASES = {
    "transaction_id": ["transaction_id", "txn_id", "id", "transactionid", "reference_id", "transaction id"],
    "user_id": ["user_id", "customer_id", "uid", "payer_id", "sender_id"],
    "amount": ["amount", "transaction_amount", "txn_amount", "value", "payment_amount", "amount (INR)", "amount_inr"],
    "merchant_name": ["merchant_name", "merchant", "merchantname", "payee", "receiver", "beneficiary", "counterparty", "merchant_category"],
    "transaction_time": ["transaction_time", "timestamp", "datetime", "date_time", "transaction_datetime", "txn_time", "created_at"],
    "location": ["location", "city", "transaction_city", "state", "district", "sender_state"],
    "device_type": ["device_type", "device", "channel_device", "platform", "channel"],
    "transaction_type": ["transaction_type", "txn_type", "type", "payment_type", "upi_type", "transaction type"],
    "is_international": ["is_international", "international", "international_flag", "cross_border"],
    "previous_transaction_count": ["previous_transaction_count", "previous_txn_count", "previous_transactions", "txn_count"],
    "avg_transaction_amount": ["avg_transaction_amount", "average_transaction_amount", "avg_amount", "mean_amount"],
    "otp_attempts": ["otp_attempts", "otp_attempt_count", "otp_count"],
    "failed_otp_attempts": ["failed_otp_attempts", "failed_otp", "otp_failures", "failed_otp_count"],
    "time_since_last_txn": ["time_since_last_txn", "time_since_last_transaction", "minutes_since_last_txn", "mins_since_last_txn"],
    "is_fraud": ["is_fraud", "fraud_flag", "fraud", "label", "target"],
}

DATE_COLUMN_ALIASES = ["transaction_date", "date", "txn_date", "payment_date"]
TIME_COLUMN_ALIASES = ["transaction_clock", "transaction_time_only", "time", "time_of_day", "payment_time"]
COUNTRY_COLUMN_ALIASES = ["country", "merchant_country", "transaction_country"]
CURRENCY_COLUMN_ALIASES = ["currency", "txn_currency"]
DESCRIPTION_COLUMN_ALIASES = ["description", "remarks", "note", "narration"]


@lru_cache(maxsize=2)
def _load_models_cached(model_dir_str: str):
    model_dir = Path(model_dir_str)
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    lr_model = joblib.load(model_dir / "logistic_regression_model.joblib")
    svm_model = joblib.load(model_dir / "svm_model.joblib")
    return preprocessor, lr_model, svm_model


def load_models(model_dir: str = None):
    if model_dir is None:
        model_dir = MODEL_DIR
    else:
        model_dir = Path(model_dir)
    return _load_models_cached(str(model_dir.resolve()))


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _find_first_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    normalized_to_original = {_normalize_name(column): column for column in df.columns}
    for alias in aliases:
        original = normalized_to_original.get(_normalize_name(alias))
        if original is not None:
            return original
    return None


def _rename_alias_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    df = df.copy()
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        source = _find_first_column(df, aliases)
        if source is not None:
            rename_map[source] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)
    return df, rename_map


def _to_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace("Rs", "", regex=False)
        .str.strip()
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return numeric.fillna(default)


def _to_binary(series: pd.Series, default: int = 0) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "y": 1,
        "n": 0,
        "international": 1,
        "domestic": 0,
    }
    mapped = normalized.map(mapping)
    numeric = pd.to_numeric(series, errors="coerce")
    return mapped.fillna(numeric).fillna(default).astype(int)


def _coerce_device_type(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    web_mask = normalized.str.contains("web|desktop|browser", regex=True)
    return pd.Series(["web" if is_web else "mobile" for is_web in web_mask], index=series.index)


def _coerce_transaction_type(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.upper()
    p2p_mask = normalized.str.contains("P2P|PERSON|PEER|FRIEND", regex=True)
    return pd.Series(["P2P" if is_p2p else "P2M" for is_p2p in p2p_mask], index=series.index)


def _build_transaction_time(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    df = df.copy()
    if "transaction_time" not in df.columns:
        date_column = _find_first_column(df, DATE_COLUMN_ALIASES)
        time_column = _find_first_column(df, TIME_COLUMN_ALIASES)
        if date_column and time_column:
            df["transaction_time"] = pd.to_datetime(
                df[date_column].astype(str).str.strip() + " " + df[time_column].astype(str).str.strip(),
                errors="coerce",
            )
            metadata["derived_columns"].append("transaction_time")
            metadata["notes"].append("Built `transaction_time` from separate date and time columns.")
        elif date_column:
            df["transaction_time"] = pd.to_datetime(df[date_column], errors="coerce")
            metadata["derived_columns"].append("transaction_time")
            metadata["notes"].append("Built `transaction_time` from a date column.")
        else:
            df["transaction_time"] = pd.Timestamp.now().floor("min")
            metadata["defaulted_columns"].append("transaction_time")
            metadata["notes"].append("No transaction time was found, so the current timestamp was used as a fallback.")
    else:
        df["transaction_time"] = pd.to_datetime(df["transaction_time"], errors="coerce")

    if df["transaction_time"].isna().any():
        df["transaction_time"] = df["transaction_time"].fillna(pd.Timestamp.now().floor("min"))
        if "transaction_time" not in metadata["defaulted_columns"]:
            metadata["defaulted_columns"].append("transaction_time")
        metadata["notes"].append("Invalid timestamps were replaced with the current time so scoring could continue.")

    return df


def _ensure_identifier_columns(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    df = df.copy()
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"BULK_{index + 1:06d}" for index in range(len(df))]
        metadata["defaulted_columns"].append("transaction_id")
    if "user_id" not in df.columns:
        df["user_id"] = range(1, len(df) + 1)
        metadata["defaulted_columns"].append("user_id")
    return df


def _derive_previous_transaction_count(df: pd.DataFrame) -> pd.Series:
    ordered = df.sort_values(["user_id", "transaction_time"]).copy()
    ordered["derived_previous_transaction_count"] = ordered.groupby("user_id").cumcount()
    return ordered.sort_index()["derived_previous_transaction_count"]


def _derive_avg_transaction_amount(df: pd.DataFrame) -> pd.Series:
    ordered = df.sort_values(["user_id", "transaction_time"]).copy()
    expanding_mean = (
        ordered.groupby("user_id")["amount"]
        .transform(lambda series: series.shift().expanding().mean())
    )
    overall_mean = float(ordered["amount"].mean()) if len(ordered) else 0.0
    ordered["derived_avg_transaction_amount"] = expanding_mean.fillna(overall_mean).fillna(0.0)
    return ordered.sort_index()["derived_avg_transaction_amount"]


def _derive_time_since_last_txn(df: pd.DataFrame) -> pd.Series:
    ordered = df.sort_values(["user_id", "transaction_time"]).copy()
    time_delta = (
        ordered.groupby("user_id")["transaction_time"]
        .diff()
        .dt.total_seconds()
        .div(60)
    )
    ordered["derived_time_since_last_txn"] = time_delta.fillna(120).clip(lower=1)
    return ordered.sort_index()["derived_time_since_last_txn"]


def _ensure_model_columns(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    df = df.copy()
    generated_user_ids = "user_id" in metadata["defaulted_columns"]

    if "amount" not in df.columns:
        amount_source = _find_first_column(df, ["debit", "credit", "value"])
        if amount_source is not None:
            df["amount"] = _to_numeric(df[amount_source], default=0.0)
            metadata["derived_columns"].append("amount")
        else:
            raise ValueError("Could not detect an amount column. Add a column like `amount`, `transaction_amount`, or `value`.")
    else:
        df["amount"] = _to_numeric(df["amount"], default=0.0)

    if "merchant_name" not in df.columns:
        description_source = _find_first_column(df, DESCRIPTION_COLUMN_ALIASES)
        if description_source is not None:
            df["merchant_name"] = df[description_source].fillna("Unknown Merchant").astype(str)
            metadata["derived_columns"].append("merchant_name")
        else:
            df["merchant_name"] = "Unknown Merchant"
            metadata["defaulted_columns"].append("merchant_name")

    if "location" not in df.columns:
        df["location"] = "Unknown"
        metadata["defaulted_columns"].append("location")

    if "device_type" not in df.columns:
        device_source = _find_first_column(df, ["app", "mode", "entry_mode"])
        if device_source is not None:
            df["device_type"] = _coerce_device_type(df[device_source])
            metadata["derived_columns"].append("device_type")
        else:
            df["device_type"] = "mobile"
            metadata["defaulted_columns"].append("device_type")
    else:
        df["device_type"] = _coerce_device_type(df["device_type"])

    if "transaction_type" not in df.columns:
        type_source = _find_first_column(df, ["purpose", "category", "payment_mode"])
        if type_source is not None:
            df["transaction_type"] = _coerce_transaction_type(df[type_source])
            metadata["derived_columns"].append("transaction_type")
        else:
            df["transaction_type"] = "P2M"
            metadata["defaulted_columns"].append("transaction_type")
    else:
        df["transaction_type"] = _coerce_transaction_type(df["transaction_type"])

    if "is_international" not in df.columns:
        country_source = _find_first_column(df, COUNTRY_COLUMN_ALIASES)
        currency_source = _find_first_column(df, CURRENCY_COLUMN_ALIASES)
        if country_source is not None:
            country_values = df[country_source].astype(str).str.strip().str.lower()
            df["is_international"] = (~country_values.isin(["india", "in", "nan", "none"])).astype(int)
            metadata["derived_columns"].append("is_international")
        elif currency_source is not None:
            currency_values = df[currency_source].astype(str).str.strip().str.upper()
            df["is_international"] = (~currency_values.isin(["INR", "NAN", "NONE"])).astype(int)
            metadata["derived_columns"].append("is_international")
        else:
            df["is_international"] = 0
            metadata["defaulted_columns"].append("is_international")
    else:
        df["is_international"] = _to_binary(df["is_international"], default=0)

    if "previous_transaction_count" not in df.columns:
        if generated_user_ids:
            df["previous_transaction_count"] = 0
            metadata["defaulted_columns"].append("previous_transaction_count")
        else:
            df["previous_transaction_count"] = _derive_previous_transaction_count(df)
            metadata["derived_columns"].append("previous_transaction_count")
    else:
        df["previous_transaction_count"] = _to_numeric(df["previous_transaction_count"], default=0).astype(int)

    if "avg_transaction_amount" not in df.columns:
        if generated_user_ids:
            df["avg_transaction_amount"] = float(df["amount"].mean()) if len(df) else 0.0
            metadata["defaulted_columns"].append("avg_transaction_amount")
        else:
            df["avg_transaction_amount"] = _derive_avg_transaction_amount(df)
            metadata["derived_columns"].append("avg_transaction_amount")
    else:
        df["avg_transaction_amount"] = _to_numeric(df["avg_transaction_amount"], default=float(df["amount"].mean()) if len(df) else 0.0)

    if "otp_attempts" not in df.columns:
        df["otp_attempts"] = 1
        metadata["defaulted_columns"].append("otp_attempts")
    else:
        df["otp_attempts"] = _to_numeric(df["otp_attempts"], default=1).clip(lower=1).astype(int)

    if "failed_otp_attempts" not in df.columns:
        otp_status_source = _find_first_column(df, ["otp_status", "status", "payment_status", "transaction_status"])
        if otp_status_source is not None:
            normalized_status = df[otp_status_source].astype(str).str.lower()
            df["failed_otp_attempts"] = normalized_status.str.contains("fail|declin|reject|timeout", regex=True).astype(int)
            metadata["derived_columns"].append("failed_otp_attempts")
        else:
            df["failed_otp_attempts"] = 0
            metadata["defaulted_columns"].append("failed_otp_attempts")
    else:
        df["failed_otp_attempts"] = _to_numeric(df["failed_otp_attempts"], default=0).clip(lower=0).astype(int)

    if "time_since_last_txn" not in df.columns:
        if generated_user_ids:
            df["time_since_last_txn"] = 120
            metadata["defaulted_columns"].append("time_since_last_txn")
        else:
            df["time_since_last_txn"] = _derive_time_since_last_txn(df)
            metadata["derived_columns"].append("time_since_last_txn")
    else:
        df["time_since_last_txn"] = _to_numeric(df["time_since_last_txn"], default=120).clip(lower=1)

    return df


def _prepare_uploaded_dataframe(csv_bytes: bytes) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")

    metadata = {
        "renamed_columns": {},
        "derived_columns": [],
        "defaulted_columns": [],
        "notes": [],
    }

    df, rename_map = _rename_alias_columns(df)
    metadata["renamed_columns"] = rename_map
    if "is_fraud" in df.columns:
        df["actual_is_fraud"] = _to_binary(df["is_fraud"], default=0)
        metadata["derived_columns"].append("actual_is_fraud")
    df = _build_transaction_time(df, metadata)
    df = _ensure_identifier_columns(df, metadata)
    df = _ensure_model_columns(df, metadata)
    metadata["derived_columns"] = list(dict.fromkeys(metadata["derived_columns"]))
    metadata["defaulted_columns"] = list(dict.fromkeys(metadata["defaulted_columns"]))
    metadata["notes"] = list(dict.fromkeys(metadata["notes"]))
    return df, metadata


def inspect_upload(csv_bytes: bytes) -> dict:
    if not csv_bytes.strip():
        raise ValueError("The uploaded CSV is empty.")

    header_df = pd.read_csv(io.BytesIO(csv_bytes), nrows=5)
    approx_rows = max(csv_bytes.count(b"\n") - 1, 0)
    file_size_mb = len(csv_bytes) / (1024 * 1024)
    return {
        "file_size_mb": round(file_size_mb, 2),
        "approx_rows": approx_rows,
        "column_count": len(header_df.columns),
        "columns": header_df.columns.tolist(),
        "sample_rows": len(header_df),
    }


def estimate_prediction_time(csv_bytes: bytes, model_name: str) -> dict:
    profile = inspect_upload(csv_bytes)
    model_multiplier = 1.35 if model_name == "SVM" else 1.0
    base_seconds = max(2.0, (profile["approx_rows"] / 45000.0) + (profile["file_size_mb"] / 20.0))
    estimated_seconds = base_seconds * model_multiplier
    lower_seconds = max(1, int(round(estimated_seconds * 0.75)))
    upper_seconds = max(lower_seconds + 1, int(round(estimated_seconds * 1.35)))
    profile["estimated_seconds_low"] = lower_seconds
    profile["estimated_seconds_high"] = upper_seconds
    return profile


def prepare_input(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = add_time_and_risk_features(df)
    df = add_risk_score(df)
    X, _ = split_features_target(df.assign(is_fraud=0))
    return X, df


def predict_bulk(
    csv_bytes: bytes,
    model_name: str = "Logistic Regression",
    return_metadata: bool = False,
    progress_callback=None,
):
    started_at = perf_counter()
    stage_timings = {}

    def _notify(progress: float, label: str):
        if progress_callback is not None:
            progress_callback(progress, label)

    _notify(0.05, "Loading trained models")
    preprocessor, lr_model, svm_model = load_models()
    model = lr_model if model_name == "Logistic Regression" else svm_model
    stage_started_at = perf_counter()
    _notify(0.20, "Reading CSV and understanding the dataset")
    df, metadata = _prepare_uploaded_dataframe(csv_bytes)
    stage_timings["data_preparation_seconds"] = round(perf_counter() - stage_started_at, 2)

    stage_started_at = perf_counter()
    _notify(0.45, "Engineering fraud risk features")
    df = add_time_and_risk_features(df)
    df = add_risk_score(df)
    stage_timings["feature_engineering_seconds"] = round(perf_counter() - stage_started_at, 2)

    stage_started_at = perf_counter()
    _notify(0.65, "Transforming the dataset for the model")
    X, _ = split_features_target(df.assign(is_fraud=0))
    X_prepared = preprocessor.transform(X)
    stage_timings["preprocessing_seconds"] = round(perf_counter() - stage_started_at, 2)

    stage_started_at = perf_counter()
    _notify(0.85, f"Running {model_name} predictions")
    df["predicted_probability"] = model.predict_proba(X_prepared)[:, 1]
    df["predicted_is_fraud"] = (df["predicted_probability"] >= 0.5).astype(int)
    stage_timings["prediction_seconds"] = round(perf_counter() - stage_started_at, 2)

    metadata["processing_summary"] = {
        "rows_processed": int(len(df)),
        "columns_processed": int(len(df.columns)),
        "model_used": model_name,
        "total_seconds": round(perf_counter() - started_at, 2),
        **stage_timings,
    }
    _notify(1.0, "Prediction complete")
    if return_metadata:
        return df, metadata
    return df
