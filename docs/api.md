# API reference

Base URL: `http://localhost:8000` locally, or the deployed URL (see the README).
Interactive docs with "Try it out": **`/docs`** (Swagger) and `/redoc`.

| Method | Path | What it does |
|---|---|---|
| POST | [`/predict`](#post-predict) | Score one transaction: score, decision, top 3 reasons |
| POST | [`/predict/batch`](#post-predictbatch) | Upload a CSV, get the scored CSV back |
| GET | [`/health`](#get-health) | Status, model version, database status, uptime |
| GET | [`/metrics`](#get-metrics) | Request count, p50/p95 latency, flag rate, drift (PSI) |
| GET | [`/transactions`](#get-transactions) | Recent predictions (live feed, review queue) |
| PATCH | [`/transactions/{trans_id}`](#patch-transactionstrans_id) | Analyst marks a transaction fraud / not fraud |

**Authentication.** If the server has `API_KEY` set (the deployed API should), `/predict`, `/predict/batch`
and both `/transactions` endpoints need the header `X-API-Key: <key>`; otherwise they return `401`. `/health`,
`/metrics` and `/docs` are always open. In Swagger, click **Authorize** and paste the key. Locally, with no
`API_KEY`, nothing needs a key.

Errors are always JSON. `401` = missing or wrong API key, `422` = your input is invalid (the body says which field and why), `404` = unknown
`trans_id`, `503` = database unavailable (try again shortly), `500` = unexpected server error (logged).

---

## POST /predict

Request: one transaction. All fields are required; unknown fields are rejected.

| Field | Type | Rules |
|---|---|---|
| `trans_id` | string | 1–64 characters, unique per transaction |
| `cc_num` | string (or integer) | 8–19 digits; may be masked with `x` |
| `trans_time` | ISO 8601 datetime | timezones are converted to UTC |
| `amount` | number | > 0 and ≤ 1,000,000 |
| `merchant`, `category` | string | category is one of the 14 Sparkov categories (others are accepted but carry no category signal) |
| `cust_lat`, `merch_lat` | number | −90 to 90 |
| `cust_long`, `merch_long` | number | −180 to 180 |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" -d '{
  "trans_id": "abc123", "cc_num": "4532xxxxxxxx1234", "trans_time": "2026-12-09T02:14:00",
  "amount": 842.50, "merchant": "fraud_Kirlin and Sons", "category": "shopping_net",
  "cust_lat": 1.3521, "cust_long": 103.8198, "merch_lat": 1.2903, "merch_long": 103.8519}'
```

```python
import requests

tx = {"trans_id": "abc123", "cc_num": "4532xxxxxxxx1234", "trans_time": "2026-12-09T02:14:00",
      "amount": 842.50, "merchant": "fraud_Kirlin and Sons", "category": "shopping_net",
      "cust_lat": 1.3521, "cust_long": 103.8198, "merch_lat": 1.2903, "merch_long": 103.8519}
headers = {"X-API-Key": "<your key>"}   # leave out if the server has no API_KEY
print(requests.post("http://localhost:8000/predict", json=tx, headers=headers, timeout=10).json())
```

Response:

```json
{
  "trans_id": "abc123",
  "score": 0.9483,
  "decision": "block",
  "top_reasons": [
    {"feature": "amount", "impact": 10.7045},
    {"feature": "hour", "impact": 1.9013},
    {"feature": "cat_shopping_net", "impact": -0.9039}
  ],
  "model_version": "lgbm-sparkov-nb"
}
```

- `score`: the model's fraud score, 0–1 (the notebook pipeline's raw probability; higher = more likely fraud).
- `decision`: `block` if score ≥ the block threshold, `review` if ≥ the review threshold, else `approve`.
  Thresholds come from `ml/models/thresholds-sparkov.json` (currently review ≥ 0.02, block ≥ 0.58, chosen in
  `ml/notebooks/fraud_pipeline.ipynb`) and are shown by `/metrics`. Review starts low on purpose: an average fraud
  costs ~$540 and a review $5, so even a small chance is worth a look.
- `top_reasons`: the 3 features with the largest SHAP values for this transaction. Positive `impact` pushes
  towards fraud, negative towards legitimate (units: the model's log-odds). Feature names are listed in the README.
- The API looks up the card's last 30 days of transactions in the database to compute the time-window features,
  then stores this transaction (so it becomes history for the next one).
- Sending the same `trans_id` again returns the stored answer and is not logged twice.

Bad input example (`amount: -1`, `trans_time: "yesterday"`) → `422`:

```json
{"detail": [
  {"type": "datetime_from_date_parsing", "loc": ["body", "trans_time"], "msg": "Input should be a valid datetime or date, input is too short", "input": "yesterday"},
  {"type": "greater_than", "loc": ["body", "amount"], "msg": "Input should be greater than 0", "input": -1}
]}
```

## POST /predict/batch

Upload a CSV (multipart field `file`, max 10,000 rows / 20 MB). Columns: the `/predict` fields
(`trans_id` optional). Raw Sparkov files (`fraudTest.csv` format) are accepted too. Extra columns are kept.
Each card's history comes from the file itself, and batch results are not logged.

```bash
curl -F "file=@simulator/sample_batch.csv" -H "X-API-Key: $API_KEY" http://localhost:8000/predict/batch -o scored.csv
```

```python
with open("simulator/sample_batch.csv", "rb") as f:
    r = requests.post("http://localhost:8000/predict/batch", files={"file": f}, headers=headers, timeout=120)
open("scored.csv", "wb").write(r.content)
```

The response is the same CSV plus `score, decision, top_reason_1..3, top_impact_1..3, model_version`.
Invalid rows → `422` listing the row numbers (header = row 1) and the problem in each.

## GET /health

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model_version": "lgbm-sparkov-nb", "model": "real", "db": "ok", "uptime_s": 5321, "issues": []}
```

`status` is `degraded` (still HTTP 200, still scoring) when the database is unreachable (`db: "down"`) or the
model file failed to load (`model: "dummy"`); `issues` says what's wrong. `db: "memory"` means no
`DATABASE_URL` is set and predictions are kept in memory only. Point the uptime checker here.

## GET /metrics

```bash
curl http://localhost:8000/metrics
```

```json
{
  "requests_total": 400, "errors_total": 0, "p50_ms": 38.42, "p95_ms": 49.42,
  "flag_rate": 0.18, "decisions": {"approve": 328, "review": 9, "block": 63},
  "psi": 0.08, "psi_window": 400,
  "requests_per_min": [{"minute": "2026-12-07T13:12:00Z", "requests": 120, "flag_rate": 0.17,
                        "avg_latency_ms": 39.1, "psi": 0.11}],
  "model_version": "lgbm-sparkov-nb", "thresholds": {"review": 0.02, "block": 0.58}
}
```

- Counted since the API process started (a restart resets them; the database keeps every prediction).
- `p50_ms` / `p95_ms`: server-side `/predict` latency over the last 1,000 predictions.
- `flag_rate`: share of the last 1,000 predictions that were `review` or `block`.
- `psi`: Population Stability Index of the last 1,000 scores vs the validation-set scores. < 0.1 stable,
  0.1–0.25 moderate shift, > 0.25 big shift. `null` until there are 50 scores. The simulator deliberately
  over-samples fraud, so expect a high PSI during the demo: that is the drift check working.
- `requests_per_min`: the last 60 minutes, one entry per minute with traffic.

## GET /transactions

Query parameters: `limit` (1–500, default 50), `decision` (comma-separated, e.g. `review,block`),
`unlabeled` (`true` = only rows no analyst has labelled), `since` (ISO time, by scoring time), `cc_num`.

```bash
curl -H "X-API-Key: $API_KEY" "http://localhost:8000/transactions?decision=review,block&unlabeled=true&limit=20"
```

```python
queue = requests.get("http://localhost:8000/transactions",
                     params={"decision": "review,block", "unlabeled": True, "limit": 20}, headers=headers).json()
```

Returns a list, newest first. Each item has every `/predict` input and output field plus
`latency_ms`, `scored_at`, `label` (`fraud` / `not_fraud` / `null`) and `labeled_at`.

## PATCH /transactions/{trans_id}

```bash
curl -X PATCH http://localhost:8000/transactions/abc123 -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" -d '{"label": "fraud"}'
```

```python
requests.patch("http://localhost:8000/transactions/abc123", json={"label": "not_fraud"}, headers=headers)
```

Returns the updated record. `404` if the `trans_id` is unknown, `422` if the label isn't `fraud` or `not_fraud`.

---

## Feature names in `top_reasons`

| Feature | Meaning |
|---|---|
| `amount` | Transaction amount ($) |
| `hour`, `day_of_week`, `is_weekend` | When it happened (UTC) |
| `txn_count_1h`, `txn_count_24h`, `txn_count_30d` | Card's number of transactions in the previous 1 h / 24 h / 30 days |
| `mean_amount_1h`, `mean_amount_24h` | Card's average amount in the previous 1 h / 24 h (0 if none) |
| `amount_vs_avg` | Amount ÷ card's 30-day average amount (1 if no history) |
| `distance_km` | Distance between the customer and the merchant |
| `is_new_merchant` | 1 if the card hasn't used this merchant in the previous 30 days |
| `cat_<category>` | Category of the purchase (one-hot) |
