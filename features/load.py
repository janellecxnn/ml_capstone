"""Load the Sparkov dataset and rename its columns to the API contract names, once.

Training, evaluation and the simulator all go through load_sparkov(), so every part of the
project sees the same columns: trans_id, cc_num, trans_time, amount, merchant, category,
cust_lat, cust_long, merch_lat, merch_long (+ is_fraud).

Works with both copies of the data:
- Kaggle's fraudTrain.csv / fraudTest.csv (kartik2112/fraud-detection)
- the Hugging Face mirror credit_card_fraud_transactions.csv, which went through Excel:
  only 1,048,575 rows, times rounded to the minute and cc_num rounded to a float.
  For that copy the exact time comes from unix_time and the card id is rebuilt from the
  card holder's name and date of birth (rounding made some different cards collide).
"""
import hashlib
from pathlib import Path

import pandas as pd

CONTRACT_COLUMNS = [
    "trans_id", "cc_num", "trans_time", "amount", "merchant", "category",
    "cust_lat", "cust_long", "merch_lat", "merch_long",
]

# Sparkov's unix_time is shifted by exactly 7 years (2557 days) from trans_date_trans_time.
_UNIX_TIME_OFFSET = pd.Timedelta(days=2557)

DATA_DIR = Path("ml/data")


def _rebuilt_card_id(first: str, last: str, dob: str) -> str:
    digest = int(hashlib.md5(f"{first}|{last}|{dob}".encode()).hexdigest(), 16)
    return "4" + str(digest)[:15]  # 16 digits, looks like a Visa number, stable across runs


def is_sparkov(df: pd.DataFrame) -> bool:
    """True if df has Sparkov's raw column names (amt, unix_time, ...) rather than the contract's."""
    return {"amt", "unix_time", "trans_num", "lat", "long"}.issubset(df.columns)


def from_sparkov(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename one raw Sparkov frame to the contract columns (+ is_fraud when present)."""
    out = pd.DataFrame({
        "trans_id": raw["trans_num"].astype(str),
        "trans_time": pd.to_datetime(raw["unix_time"], unit="s") + _UNIX_TIME_OFFSET,
        "amount": raw["amt"].astype(float),
        "merchant": raw["merchant"].astype(str),
        "category": raw["category"].astype(str),
        "cust_lat": raw["lat"], "cust_long": raw["long"],
        "merch_lat": raw["merch_lat"], "merch_long": raw["merch_long"],
    })
    if "is_fraud" in raw.columns:
        out["is_fraud"] = raw["is_fraud"].astype(int)
    if pd.api.types.is_integer_dtype(raw["cc_num"]):
        out["cc_num"] = raw["cc_num"].astype(str)
    else:  # rounded float: rebuild a per-person id instead
        keys = raw[["first", "last", "dob"]].astype(str)
        ids = {k: _rebuilt_card_id(*k) for k in keys.drop_duplicates().itertuples(index=False)}
        out["cc_num"] = [ids[k] for k in keys.itertuples(index=False)]
    return out


def _read_one(path: Path) -> pd.DataFrame:
    return from_sparkov(pd.read_csv(path))


def default_paths() -> list[Path]:
    kaggle = [DATA_DIR / "fraudTrain.csv", DATA_DIR / "fraudTest.csv"]
    if all(p.exists() for p in kaggle):
        return kaggle
    mirror = DATA_DIR / "credit_card_fraud_transactions.csv"
    if mirror.exists():
        return [mirror]
    raise FileNotFoundError(
        "No dataset in ml/data/. Download fraudTrain.csv and fraudTest.csv from "
        "https://www.kaggle.com/datasets/kartik2112/fraud-detection into ml/data/ (see README)."
    )


def load_sparkov(paths: list[Path] | None = None) -> pd.DataFrame:
    """All rows from the given CSVs (default: whatever is in ml/data/), oldest first."""
    frames = [_read_one(Path(p)) for p in (paths or default_paths())]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("trans_time", kind="mergesort").reset_index(drop=True)
    return df[CONTRACT_COLUMNS + ["is_fraud"]]
