"""Shared feature engineering. Used by BOTH training (ml/) and serving (api/)."""
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trans_time"] = pd.to_datetime(df["trans_time"])
    df["hour"] = df["trans_time"].dt.hour
    df["is_weekend"] = (df["trans_time"].dt.dayofweek >= 5).astype(int)
    # TODO (A): customer 1h/24h counts, amount_vs_avg, distance, is_new_merchant, category encoding
    return df
