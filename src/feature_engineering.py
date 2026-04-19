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


def add_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    score = np.zeros(len(df), dtype=float)
    score += (df["amount"] > 20000).astype(int) * 8
    score += (df["amount"] > 12000).astype(int) * 5
    score += df["otp_risk"].astype(int) * 6
    score += df["rapid_txn_flag"].astype(int) * 4
    score += df["location_risk"].astype(int) * 4
    score += df["is_night"].astype(int) * 3
    score += df["device_risk"].astype(int) * 3
    score += df["international_risk"].astype(int) * 5
    score += np.minimum(5, df["failed_otp_attempts"].to_numpy(dtype=float) * 2)
    score += np.minimum(5, (df["previous_transaction_count"] >= 8).astype(int))
    df["fraud_risk_score"] = np.clip(score * 8, 0, 100).astype(int)
    return df
