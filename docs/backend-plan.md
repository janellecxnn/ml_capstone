# Backend Plan (Role B)

Owner: B · Last updated: 13 Dec 2026 (Phases 0–4 done, deployed load test passed)

The backend covers everything from a transaction arriving to a score going out. The model belongs to A and the UI belongs to C.
The backend's job is to take A's model and C's UI and make them work together reliably and quickly.

---

## 0. Blockers to sort out today

| # | Issue | Why it matters | Action |
|---|-------|----------------|--------|
| 1 | ~~Which dataset?~~ | | **Decided (7 Dec): Sparkov** (`fraudTrain.csv` / `fraudTest.csv`), matching the team guide and the API contract. Still to confirm with A: the column names and the history window (section 2a). |
| 2 | ~~`creditcard.csv` (150 MB) in the repo root~~ | | **Resolved:** the file was removed. Keep datasets in `ml/data/` (gitignored). |
| 3 | `git` and `docker` aren't installed on this machine. | Without git you can't branch or open PRs. Docker is needed later for C's compose setup. | Install Git for Windows now. Docker Desktop can wait. |

---

## 1. Architecture

```
            ┌──────────── FastAPI (api/) ─────────────┐
 client ──► │ routes ─► service ─► features.build ─► model + SHAP
 (UI /      │              │                            │
 simulator) │              └──► repository (Mongo / in-memory)
            │                      ▲ history + logs     │
            │ metrics (in-memory latency, counts, PSI)  │
            └───────────────────────────────────────────┘
```

### Target file layout

```
api/
├── main.py          # app factory, lifespan (load model + DB once), exception handlers, routers
├── config.py        # settings from env: DATABASE_URL, MODEL_PATH, THRESHOLDS_PATH, ...
├── schemas.py       # Pydantic models: the contract
├── model.py         # ModelService: load joblib + thresholds, predict(), explain(); dummy fallback
├── repository.py    # Repository interface + MongoRepository + MemoryRepository
├── metrics.py       # latency ring buffer, counters, PSI
├── service.py       # score_one(tx) / score_batch(df): history → features → model → log
└── routes/
    ├── predict.py       # POST /predict, POST /predict/batch
    ├── transactions.py  # GET /transactions, PATCH /transactions/{id}
    └── system.py        # GET /health, GET /metrics
simulator/
└── replay.py        # stream test rows to /predict at N/sec; --seed-db pre-loads history
tests/
├── conftest.py      # TestClient with MemoryRepository + dummy model injected
├── test_schemas.py
├── test_predict.py
├── test_batch.py
└── test_transactions.py
docs/
├── api.md
└── troubleshooting.md
```

### Design decisions

- **The repository pattern** gives `MongoRepository` (production) and `MemoryRepository` (tests and local dev without a DB) the same interface. Tests never touch the network, and CI needs no secrets.
- **One `transactions` collection** stores both the prediction log and the customer history, because every scored transaction becomes history for the next one. It has an index on `(cc_num, trans_time)` and a unique index on `trans_id`.
- **The model loads once at startup** through FastAPI's `lifespan`. If the model file is missing, the API falls back to the dummy model and `/health` reports `"status": "degraded"`. The API keeps running.
- **If the DB is down**, the API still scores the transaction using empty history, skips the log write, and flags the problem in `/health`. A fraud API that goes down with its database is a bad demo.
- **Thresholds come from `ml/models/thresholds.json`**, not from hard-coded `0.5`/`0.8`.

---

## 2. Interfaces to agree on

### 2a. With A: how serving calls the feature code

Time-window features need past transactions. The proposed agreement:

```python
# features/build.py (owned by A)
FEATURE_COLUMNS: list[str]          # exact column order the model expects

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df = raw transactions (contract column names), any number of customers.
    Returns one row per input row. Each row's window features use ONLY that
    customer's rows strictly before it in time (no leakage)."""
```

At serving time, B fetches the customer's **last 30 days** of history from the DB, appends the new transaction, calls `build_features`, and keeps the last row.
The function then behaves the same way in training and in the API.

Things to confirm with A:
- [ ] Column names in training use the contract names (`amount`, `trans_time`, …), not Sparkov's raw `amt` and `trans_date_trans_time`. Rename them **once** in a loader.
- [ ] `amount_vs_avg` averages over a defined window (30 days?), not "all time". Serving can't load all of a customer's history.
- [ ] `is_new_merchant` uses the same window.
- [ ] Category encoding is saved with the model, inside a sklearn `Pipeline` or as a mapping in the joblib, so serving encodes the same way.
- [ ] `thresholds.json` format: `{"review": 0.3, "block": 0.7, "model_version": "lgbm-v1", "reference_scores": [...]}`. The `reference_scores` field holds a sample of test-set scores, used for drift (PSI).

### 2b. With C: the endpoints the UI calls

| Method | Path | Request | Response |
|--------|------|---------|----------|
| POST | `/predict` | Transaction JSON | Prediction JSON (the contract) |
| POST | `/predict/batch` | multipart CSV file (`file`) | CSV with `score, decision, top_reason_1..3` columns added |
| GET | `/health` | – | `{status, model_version, uptime_s, db: "ok"\|"down", model: "real"\|"dummy"}` |
| GET | `/metrics` | – | `{requests_total, p50_ms, p95_ms, flag_rate, psi, requests_per_min: [...]}` |
| GET | `/transactions` | `?limit=50&decision=review,block&unlabeled=true&since=<iso>` | list of logged predictions, newest first |
| PATCH | `/transactions/{trans_id}` | `{"label": "fraud" \| "not_fraud"}` | updated record; 404 if the ID is unknown |

Stored document shape (what `/transactions` returns):

```json
{
  "trans_id": "abc123", "cc_num": "...", "trans_time": "...", "amount": 842.5,
  "merchant": "...", "category": "...", "cust_lat": 0, "cust_long": 0, "merch_lat": 0, "merch_long": 0,
  "score": 0.91, "decision": "block", "top_reasons": [...], "model_version": "lgbm-v1",
  "latency_ms": 42.1, "scored_at": "2026-12-09T02:14:00.123Z",
  "label": null, "labeled_at": null
}
```

Share this table with C **today** so the review queue and monitoring pages can be built against it.

---

## 3. Schema hardening (contract → Pydantic)

Changes to the current `api/schemas.py`:
- `trans_time: datetime` instead of `str` (Pydantic rejects bad dates with a 422)
- `cc_num`: digits only (or masked `x`), 12–19 chars; `trans_id`: non-empty, max 64 chars
- `amount`: `> 0` and `<= 1_000_000`
- lat in `[-90, 90]`, long in `[-180, 180]`
- `decision: Literal["approve", "review", "block"]`; `score: float` in `[0, 1]`
- `model_config = ConfigDict(extra="forbid")` on input, so typos like `"ammount"` fail loudly
- An `example` in each schema so `/docs` comes pre-filled for the demo

---

## 4. Build order (checklist)

Each phase ends in something that works and is merged. Ship small PRs.

### Phase 0: Setup (7 Dec, ~1h)
- [x] Dataset: Sparkov
- [ ] Install Git (or GitHub Desktop) and clone the team repo
- [x] Download Sparkov from Kaggle into `ml/data/` (needed later for the simulator and parity test)
- [x] `python -m venv .venv` → `.venv\Scripts\activate` → `pip install -r requirements.txt`
- [x] `uvicorn api.main:app --reload`, open http://localhost:8000/docs, run `pytest` (3 passed, ruff clean)
- [ ] Create a free MongoDB Atlas cluster (**Singapore region**, to match the API host), add a DB user, allow network access from anywhere (`0.0.0.0/0`), and put the URL in `.env`

### Phase 1: Real plumbing with the dummy model (7–8 Dec) → `feat/api-core`
- [x] `config.py`: settings from env (with `python-dotenv`)
- [x] Harden `schemas.py` (section 3)
- [x] `repository.py`: `MemoryRepository` first, then `MongoRepository` (indexes, `serverSelectionTimeoutMS=2000`)
- [x] `model.py`: `DummyModel` behind the same interface the real one will use
- [x] `service.score_one()`: fetch history → (features) → score → reasons → log, timing each step
- [x] `/predict`, `/health` with DB and model status
- [x] `GET /transactions`, `PATCH /transactions/{id}` (C needs these for the review queue)
- [x] `tests/conftest.py` with injected repo/model; 33 tests pass, ruff clean
- [x] `MongoRepository` checked against mongomock, plus a real server run with an unreachable DB (degrades correctly)
- [x] Connect to the real Atlas cluster and run `/predict` → `/transactions` → `PATCH` (7 Dec: ~25–35 ms per `/predict` locally, indexes created)
- [ ] Tell C: "the endpoints in 2b are live locally"

Notes from Phase 1:
- `/predict` is **idempotent**: sending the same `trans_id` again returns the stored answer and isn't logged twice. The simulator must give every replayed row a fresh `trans_id`.
- The MongoDB connection opens on first use, not at startup. A DB that's unreachable at startup (including a failed DNS lookup) leaves the API running in degraded mode instead of crashing it.
- The home router doesn't answer DNS SRV lookups, so the local `.env` uses the standard `mongodb://host1,host2,host3/...` form of the Atlas URL. Hosts like Render can use the `mongodb+srv://` form. (Troubleshooting-guide entry.)
- `ruff` isn't pinned in `requirements.txt`, so CI gets the latest version (0.17 on 7 Dec), which also enforces the `B` and `UP` rules. Backend code is written to pass them. Tell C, so their frontend code passes too.

### Phase 2: Batch, metrics, simulator (9 Dec) → `feat/batch-metrics`, `feat/simulator`
- [x] Add `python-multipart` to requirements (FastAPI file uploads need it)
- [x] `/predict/batch`: validate columns and every row (row numbers in the 422), cap at 10k rows / 20 MB, score vectorised (history comes from the CSV itself), return the CSV. Raw Sparkov files accepted too
- [x] `metrics.py`: deque of the last 1,000 latencies → p50/p95; per-minute counters; flag rate; PSI of recent scores vs `reference_scores`
- [x] Seeding lives in `simulator/replay.py --seed-db` (writes each demo card's previous 30 days straight to MongoDB as `seed: true` records, hidden from `/transactions`)
- [x] `simulator/replay.py --rate 3 --url ...`: chronological, `--fraud-boost` picks cards that see fraud soon. **Changed:** times are shifted by whole weeks instead of rewritten to "now" (squashing weeks into minutes would make every 1h/24h feature fire); each run gets fresh card numbers and trans_ids. `--export-csv` writes a CSV for the batch demo

### Phase 3: Plug in A's model (10 Dec) → `feat/real-model`
- [x] `RealModel`: `joblib.load` once; `features.build_features` → `FEATURE_COLUMNS` → `predict_proba`
- [x] SHAP top 3 by |impact| → `top_reasons`, via LightGBM's `pred_contrib` (the same TreeSHAP values as `shap.TreeExplainer`, no extra import at startup)
- [x] Thresholds and `model_version` read from `thresholds.json`
- [x] Parity test: the API's score for a test row equals A's offline score for the same row (catches feature skew)
- [x] Bump the API version (1.0.0); `/health` shows `lgbm-v1`
- [x] 8 Dec: model `lgbm-v2` (calibrated scores, trained only on cards with history); optional `API_KEY` → `X-API-Key` required on `/predict*` and `/transactions*`
- [x] 13 Dec: the API serves the notebook's pipeline (`ml/notebooks/fraud_pipeline.ipynb` → `fraud_model_sparkov.pkl`, version `lgbm-sparkov-nb`, review 0.02 / block 0.58 in `thresholds-sparkov.json`). `NotebookModel` + `notebook_features()` in `api/model.py`; run over the dataset they reproduce the notebook's test results exactly (PR-AUC 0.973, 772/786 caught). The pickle was saved with scikit-learn 1.7.2 and is adapted to 1.9 on load. With 30 days of history instead of the full past, 99.5% of test-month decisions are unchanged. `lgbm-v2` still works via `MODEL_PATH` / `THRESHOLDS_PATH`

### Phase 4: Hardening (11 Dec) → `fix/error-handling`
- [x] Global exception handler → `{"error": "...", "detail": "..."}` with the right status codes, never a stack trace
- [x] Bad input on every endpoint returns a clear 422 (test each one)
- [x] Missing/corrupt model or a DB outage degrades as described in section 1 (tested by injecting failures; `/health` lists `issues`)
- [ ] Per-request time budget: if the DB history read takes longer than ~150 ms, score without history (not done: the circuit breaker below covers outages; revisit if Atlas latency is a problem)
- [x] Circuit breaker: once the DB has failed, skip it for ~30 s. Measured in Phase 1: with the DB down, `/predict` waits out the timeout 3 times (get, history, insert) ≈ 3 × `DB_TIMEOUT_MS`
- [x] CORS enabled (in case C's UI calls the API from a browser)
- [x] Load test: 200 requests at 5/s against the deployed URL; confirm **p95 < 300 ms**; record the numbers for the slides. 13 Dec, https://fraud-detection-api-rnjk.onrender.com: 0 errors, 16/16 fraud flagged, server p50 128 ms / p95 194 ms, round trip p50 192 / p95 297 ms. Test rows deleted afterwards

### Phase 5: Freeze and docs (12–13 Dec)
- [ ] 12 Dec: bug fixes only
- [x] `docs/api.md`: one curl and one Python example per endpoint
- [x] `docs/troubleshooting.md`: DB unreachable (Atlas IP allow-list), model file missing, 422 meanings, Render cold start (~30–50 s on the free tier: ping `/health` before the demo)

---

## 5. Definition of done

- [x] The deployed `/predict` returns real scores with reasons, **p95 < 300 ms** (194 ms server-side)
- [x] All tests pass (84 locally; no DB or secrets needed, thanks to `MemoryRepository`)
- [x] Bad input returns a clear 422 JSON error, never a 500 or a crash
- [x] Every prediction is logged and analysts can label it via PATCH

## 6. Risks

| Risk | Mitigation |
|------|-----------|
| Training/serving feature skew | Shared `features/` code + the parity test in Phase 3 |
| Atlas latency from the host | Put both in Singapore; the 150 ms history budget falls back to no history |
| Render free-tier cold start during the demo | Uptime pinger (C) + manual `/health` call 1 minute before presenting |
| A's model arrives late | The dummy model sits behind the same interface, so the rest of the system can be finished without it |
| Python version drift | Resolved: CI and Docker use Python 3.13 like local, and ML libraries are pinned |
