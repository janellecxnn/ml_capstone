import pandas as pd
import pytest

from features.build import FEATURE_COLUMNS, build_features, haversine_km


def tx(i, card="c1", time="2026-12-01T12:00:00", amount=10.0, merchant="m1", category="grocery_pos"):
    return {"trans_id": f"t{i}", "cc_num": card, "trans_time": time, "amount": amount,
            "merchant": merchant, "category": category,
            "cust_lat": 1.35, "cust_long": 103.82, "merch_lat": 1.29, "merch_long": 103.85}


def test_columns_and_order_preserved():
    df = pd.DataFrame([tx(1, time="2026-12-02T00:00:00"), tx(2, time="2026-12-01T00:00:00")],
                      index=[10, 20])
    out = build_features(df)
    assert list(out.columns) == FEATURE_COLUMNS
    assert list(out.index) == [10, 20]


def test_windows_only_use_earlier_transactions():
    df = pd.DataFrame([
        tx(1, time="2026-12-01T10:00:00", amount=10),
        tx(2, time="2026-12-01T10:30:00", amount=30),
        tx(3, time="2026-12-01T11:00:00", amount=200),   # the row we check
        tx(4, time="2026-12-01T11:10:00", amount=999),   # later: must not count
        tx(5, card="other", time="2026-12-01T10:45:00", amount=500),  # another card: must not count
    ])
    row = build_features(df).iloc[2]
    assert row["txn_count_1h"] == 2      # 10:00 is exactly 1h before 11:00 -> window [t-1h, t) includes it
    assert row["mean_amount_1h"] == 20
    assert row["txn_count_24h"] == 2
    assert row["amount_vs_avg"] == pytest.approx(10.0)
    assert row["is_new_merchant"] == 0
    first = build_features(df).iloc[0]
    assert first["txn_count_24h"] == 0 and first["amount_vs_avg"] == 1.0 and first["is_new_merchant"] == 1


def test_same_answer_with_full_data_or_history_only():
    """The API rebuilds features from 30 days of history; training sees everything at once."""
    rows = [tx(i, time=f"2026-11-{d:02d}T{h:02d}:00:00", amount=5 + i, merchant=f"m{i % 3}")
            for i, (d, h) in enumerate([(1, 9), (5, 10), (15, 23), (28, 2), (29, 5), (30, 6)])]
    full = build_features(pd.DataFrame(rows)).iloc[-1]
    recent = [r for r in rows if r["trans_time"] >= "2026-10-31T06:00:00"]
    assert build_features(pd.DataFrame(recent)).iloc[-1].equals(full)


def test_category_one_hot_and_unknown_category():
    out = build_features(pd.DataFrame([tx(1, category="travel"), tx(2, category="something_new")]))
    assert out.loc[0, "cat_travel"] == 1 and out.filter(like="cat_").iloc[0].sum() == 1
    assert out.filter(like="cat_").iloc[1].sum() == 0


def test_time_and_distance_features():
    out = build_features(pd.DataFrame([tx(1, time="2026-12-05T02:30:00")])).iloc[0]  # a Saturday
    assert out["hour"] == 2 and out["day_of_week"] == 5 and out["is_weekend"] == 1
    assert out["distance_km"] == pytest.approx(haversine_km(1.35, 103.82, 1.29, 103.85))


def test_missing_column_is_clear_error():
    with pytest.raises(ValueError, match="amount"):
        build_features(pd.DataFrame([tx(1)]).drop(columns="amount"))
