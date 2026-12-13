"""Replay test-set transactions to the API as a live stream (for the demo).

    python -m simulator.replay                                   # local API, 3 per second
    python -m simulator.replay --url https://<your-api>.onrender.com --rate 4
    python -m simulator.replay --seed-db                         # pre-load 30 days of history first
    python -m simulator.replay --export-csv sample.csv --limit 300   # write a CSV for /predict/batch

How it works
- Picks --customers cards from the test months, about half of them cards that suffer fraud soon after
  --start (the "fraud boost": a livelier demo than the real 0.6% fraud rate).
- Sends their transactions in time order at --rate per second.
- Times are shifted by a whole number of weeks so they land in the last week. Hour of day and weekday
  stay the same (the model uses both). Gaps between a card's transactions are unchanged, so the
  1h / 24h / 30-day features match what the model saw in training.
- Every run gets fresh card numbers and trans_ids, so runs never mix with each other's history and
  the API (which ignores repeated trans_ids) scores every row.
- --seed-db writes each card's previous 30 days straight into MongoDB (DATABASE_URL from .env) as
  history, hidden from the live feed, so features are realistic from the first transaction.
  Without it, history builds up as the replay runs.
"""
import argparse
import hashlib
import os
import secrets
import sys
import time
from collections import Counter
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import requests

from features.build import HISTORY_DAYS
from features.load import CONTRACT_COLUMNS, load_sparkov

COLORS = {"approve": "\033[32m", "review": "\033[33m", "block": "\033[31m"}
RESET = "\033[0m"


def pick_rows(df: pd.DataFrame, start: pd.Timestamp, customers: int, fraud_share: float, seed: int):
    """Choose the cards to replay. Returns (rows to stream, the same cards' earlier history)."""
    rng = np.random.default_rng(seed)
    after = df[df["trans_time"] >= start]
    soon = after[after["trans_time"] < start + pd.Timedelta(days=7)]
    fraud_cards = soon.loc[soon["is_fraud"] == 1, "cc_num"].unique()
    other_cards = np.setdiff1d(after["cc_num"].unique(), fraud_cards)
    n_fraud = min(len(fraud_cards), round(customers * fraud_share))
    chosen = np.concatenate([
        rng.choice(fraud_cards, n_fraud, replace=False) if n_fraud else np.array([], dtype=object),
        rng.choice(other_cards, min(len(other_cards), customers - n_fraud), replace=False),
    ])
    mine = df[df["cc_num"].isin(chosen)]
    stream = mine[mine["trans_time"] >= start].sort_values("trans_time", kind="mergesort")
    history = mine[(mine["trans_time"] < start)
                   & (mine["trans_time"] >= start - pd.Timedelta(days=HISTORY_DAYS))]
    return stream, history


def disguise(rows: pd.DataFrame, run_id: str, shift: pd.Timedelta) -> pd.DataFrame:
    """Fresh card numbers and trans_ids for this run; times moved by a whole number of weeks."""
    out = rows.copy()
    out["cc_num"] = [
        "4" + str(int(hashlib.sha1(f"{c}|{run_id}".encode()).hexdigest(), 16))[:15] for c in out["cc_num"]
    ]
    out["trans_id"] = [f"{t[:20]}-{run_id}" for t in out["trans_id"]]
    out["trans_time"] = out["trans_time"] + shift
    return out


def week_shift(start: pd.Timestamp) -> pd.Timedelta:
    now = pd.Timestamp(datetime.now(UTC).replace(tzinfo=None))
    return pd.Timedelta(weeks=int((now - start) / pd.Timedelta(weeks=1)))


def seed_database(history: pd.DataFrame) -> int:
    from dotenv import load_dotenv

    from api.repository import MongoRepository

    load_dotenv()
    url = os.getenv("DATABASE_URL", "")
    if not url or "<" in url:
        sys.exit("--seed-db needs DATABASE_URL (the same database the API uses) in .env")
    now = datetime.now(UTC).replace(tzinfo=None)
    records = [{
        **{k: (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v) for k, v in row.items()},
        "score": 0.0, "decision": "approve", "top_reasons": [], "model_version": "history-seed",
        "latency_ms": 0.0, "scored_at": now, "label": None, "labeled_at": None, "seed": True,
    } for row in history[CONTRACT_COLUMNS].to_dict("records")]
    return MongoRepository(url, os.getenv("DB_NAME", "fraud"), timeout_ms=10_000).insert_many(records)


def to_payload(row: dict) -> dict:
    payload = {k: row[k] for k in CONTRACT_COLUMNS}
    payload["trans_time"] = row["trans_time"].isoformat()
    return payload


def stream(rows: pd.DataFrame, url: str, rate: float, api_key: str | None = None) -> None:
    session = requests.Session()
    if api_key:
        session.headers["X-API-Key"] = api_key
    counts, caught, frauds, latencies = Counter(), 0, 0, []
    interval = 1.0 / rate
    print(f"Streaming {len(rows):,} transactions to {url}/predict at {rate}/s. Ctrl+C to stop.\n")
    next_at = time.perf_counter()
    try:
        for i, row in enumerate(rows.to_dict("records"), 1):
            next_at += interval
            body = to_payload(row)
            for attempt in range(3):
                try:
                    t = time.perf_counter()
                    r = session.post(f"{url}/predict", json=body, timeout=30)
                    latencies.append((time.perf_counter() - t) * 1000)
                    break
                except requests.RequestException as e:
                    print(f"  ! {e.__class__.__name__}, retrying ({attempt + 1}/3)")
                    time.sleep(2 * (attempt + 1))
            else:
                sys.exit("API unreachable. Is it running? (check /health)")
            if r.status_code == 401:
                sys.exit("401: the API wants an API key. Pass --api-key or set API_KEY in .env.")
            if r.status_code != 200:
                print(f"  ! HTTP {r.status_code}: {r.text[:200]}")
                continue
            res = r.json()
            d = res["decision"]
            counts[d] += 1
            truth = " FRAUD" if row["is_fraud"] else ""
            frauds += row["is_fraud"]
            caught += bool(row["is_fraud"]) and d != "approve"
            print(f"{i:5d} {COLORS[d]}{d:7s}{RESET} {res['score']:.3f}  ${row['amount']:>9,.2f}  "
                  f"{row['category']:14s} {row['merchant'][:28]:28s}{truth}")
            time.sleep(max(0.0, next_at - time.perf_counter()))
    except KeyboardInterrupt:
        print("\nStopped.")
    if latencies:
        print(f"\nSent {sum(counts.values())}: {dict(counts)}. Fraud flagged: {caught}/{frauds}. "
              f"Round-trip latency p50 {np.percentile(latencies, 50):.0f} ms, "
              f"p95 {np.percentile(latencies, 95):.0f} ms")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    ap.add_argument("--api-key", default=None, help="X-API-Key for a protected API (default: API_KEY from .env)")
    ap.add_argument("--rate", type=float, default=3.0, help="transactions per second (default 3)")
    ap.add_argument("--customers", type=int, default=40, help="how many cards to replay (default 40)")
    ap.add_argument("--fraud-boost", type=float, default=0.5,
                    help="share of the cards picked because they see fraud soon (default 0.5)")
    ap.add_argument("--start", default="2020-01-15", help="replay from this date in the data")
    ap.add_argument("--limit", type=int, default=3000, help="max transactions to send (default 3000)")
    ap.add_argument("--seed", type=int, default=7, help="random seed for picking cards")
    ap.add_argument("--seed-db", action="store_true", help="pre-load 30 days of history into MongoDB")
    ap.add_argument("--export-csv", help="write the rows to this CSV instead of streaming them")
    args = ap.parse_args(argv)

    print("Loading the dataset...")
    df = load_sparkov()
    start = pd.Timestamp(args.start)
    rows, history = pick_rows(df, start, args.customers, args.fraud_boost, args.seed)
    rows = rows.head(args.limit)
    run_id = secrets.token_hex(3)
    shift = week_shift(start)
    rows, history = disguise(rows, run_id, shift), disguise(history, run_id, shift)
    print(f"Run {run_id}: {rows['cc_num'].nunique()} cards, {len(rows):,} transactions "
          f"({int(rows['is_fraud'].sum())} fraud), times shifted by {shift.days} days")

    if args.export_csv:
        out = pd.concat([history, rows])[CONTRACT_COLUMNS + ["is_fraud"]]
        out.to_csv(args.export_csv, index=False)
        print(f"Wrote {len(out):,} rows (history first, then the replay rows) to {args.export_csv}")
        return
    if args.seed_db:
        print(f"Seeding {len(history):,} history rows into MongoDB...")
        print(f"  inserted {seed_database(history):,}")
    from dotenv import load_dotenv

    load_dotenv()
    stream(rows, args.url.rstrip("/"), args.rate, args.api_key or os.getenv("API_KEY"))


if __name__ == "__main__":
    main()
