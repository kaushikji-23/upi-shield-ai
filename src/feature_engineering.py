import numpy as np
import pandas as pd

UNUSUAL_LOCATIONS = ["Goa", "Jaipur", "Lucknow"]
NIGHT_HOURS = list(range(0, 6)) + list(range(22, 24))


def add_time_and_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["transaction_hour"] = df["transaction_time"].dt.hour
    df["is_night"] = df["transaction_hour"].isin(NIGHT_HOURS).astype(int)
    df["location_risk"] = df["location"].isin(UNUSUAL_LOCATIONS).astype(int)
    df["rapid_txn_flag"] = ((df["previous_transaction_count"] >= 5) & (df["time_since_last_txn"] < 30)).astype(int)
    df["amount_risk"] = (df["amount"] > 15000).astype(int)
    df["otp_risk"] = ((df["failed_otp_attempts"] >= 2) | (df["otp_attempts"] >= 4)).astype(int)
    df["international_risk"] = df["is_international"].astype(int)
    df["device_risk"] = ((df["transaction_type"] == "P2P") & (df["device_type"] == "web")).astype(int)
    return df


def calculate_fraud_risk_score(row: pd.Series) -> int:
    score = 0
    score += 8 if row["amount"] > 20000 else 0
    score += 5 if row["amount"] > 12000 else 0
    score += 6 if row["otp_risk"] == 1 else 0
    score += 4 if row["rapid_txn_flag"] == 1 else 0
    score += 4 if row["location_risk"] == 1 else 0
    score += 3 if row["is_night"] == 1 else 0
    score += 3 if row["device_risk"] == 1 else 0
    score += 5 if row["international_risk"] == 1 else 0
    score += min(5, row["failed_otp_attempts"] * 2)
    score += min(5, int(row["previous_transaction_count"] >= 8))
    return int(np.clip(score * 8, 0, 100))


def add_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fraud_risk_score"] = df.apply(calculate_fraud_risk_score, axis=1)
    return df
