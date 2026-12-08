"""Shared feature engineering. Used by BOTH training (ml/) and serving (api/).

build_features(df) takes raw transactions with the contract column names, for any number of
customers, and returns one row of model features per input row (same index, same order).
Every customer-history feature uses only that customer's transactions strictly BEFORE the
row's trans_time, so the function gives the same answer in training (whole dataset at once)
and in the API (one customer's last HISTORY_DAYS of history + the new transaction).
"""
import itertools

import numpy as np
import pandas as pd

# The API must fetch at least this much history per customer for features to match training.
HISTORY_DAYS = 30

# The 14 Sparkov categories. Fixed list (not learned), so training and serving encode the same way;
# an unknown category simply gets all zeros.
CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]

FEATURE_COLUMNS = [
    "amount", "hour", "day_of_week", "is_weekend",
    "txn_count_1h", "mean_amount_1h", "txn_count_24h", "mean_amount_24h",
    "txn_count_30d", "amount_vs_avg", "distance_km", "is_new_merchant",
    *[f"cat_{c}" for c in CATEGORIES],
]

REQUIRED_COLUMNS = ["cc_num", "trans_time", "amount", "merchant", "category",
                    "cust_lat", "cust_long", "merch_lat", "merch_long"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _to_naive_utc(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def _window_stats(cards: np.ndarray, times: np.ndarray, amounts: np.ndarray, hours: int):
    """Count and mean amount of each row's previous transactions in [t - hours, t).
    Rows must be sorted by card, then time. Returns (count, mean); mean is 0 when count is 0."""
    n = len(cards)
    t = times.astype("datetime64[us]").astype(np.int64)
    window = np.int64(hours) * 3_600_000_000
    bounds = np.r_[0, np.flatnonzero(cards[1:] != cards[:-1]) + 1, n]
    start, end = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    for a, b in itertools.pairwise(bounds):
        tt = t[a:b]
        start[a:b] = a + np.searchsorted(tt, tt - window, side="left")
        end[a:b] = a + np.searchsorted(tt, tt, side="left")
    csum = np.r_[0.0, np.cumsum(amounts)]
    count = end - start
    total = csum[end] - csum[start]
    mean = np.divide(total, count, out=np.zeros(n), where=count > 0)
    return count.astype(float), mean


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"build_features: missing columns {missing}")

    original_index = df.index
    d = df[REQUIRED_COLUMNS].reset_index(drop=True)
    d["cc_num"] = d["cc_num"].astype(str)
    d["trans_time"] = _to_naive_utc(d["trans_time"])
    d["amount"] = d["amount"].astype(float)
    d["_pos"] = np.arange(len(d))
    # Sort by customer and time; stable, so equal times keep their input order.
    d = d.sort_values(["cc_num", "trans_time", "_pos"], kind="mergesort")

    out = pd.DataFrame(index=d.index)
    out["amount"] = d["amount"]
    out["hour"] = d["trans_time"].dt.hour
    out["day_of_week"] = d["trans_time"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Windows over each customer's PREVIOUS transactions: [t - w, t), so the row itself and
    # anything at the same instant are excluded (the API only has history strictly before t).
    amount = d["amount"].to_numpy()
    for hours, suffix in [(1, "1h"), (24, "24h"), (24 * HISTORY_DAYS, "30d")]:
        count, mean = _window_stats(d["cc_num"].to_numpy(), d["trans_time"].to_numpy(), amount, hours)
        out[f"txn_count_{suffix}"] = count
        if suffix == "30d":
            out["amount_vs_avg"] = np.where(count > 0, amount / np.where(mean > 0, mean, 1.0), 1.0)
        else:
            out[f"mean_amount_{suffix}"] = mean

    out["distance_km"] = haversine_km(d["cust_lat"], d["cust_long"], d["merch_lat"], d["merch_long"])

    # New merchant: this card hasn't used this merchant in the previous HISTORY_DAYS days.
    prev = d.groupby(["cc_num", "merchant"], sort=False)["trans_time"].shift()
    gap = d["trans_time"] - prev
    seen = (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=HISTORY_DAYS))
    out["is_new_merchant"] = (~seen).astype(int)

    for c in CATEGORIES:
        out[f"cat_{c}"] = (d["category"] == c).astype(int)

    out = out.sort_index()[FEATURE_COLUMNS].astype(float)
    out.index = original_index
    return out
