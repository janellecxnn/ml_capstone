# Real-time fraud detection

**NUS Fintech Society ML/AI Capstone, Dec 2026.** A fraud scoring API and analyst dashboard. Every card
transaction gets a **risk score**, a **decision** (approve / review / block) and the **top three reasons**
it was flagged, in well under 300 ms.

| | |
|---|---|
| 🖥️ Live dashboard | `https://<your-app>.streamlit.app` *(add after deploying, see [docs/deployment.md](docs/deployment.md))* |
| ⚙️ Live API (Swagger docs) | `https://<your-api>.onrender.com/docs` |
| 📈 Uptime status | `https://stats.uptimerobot.com/<your-page>` |

> ⚠️ Student project trained on **synthetic** data. Not financial advice and not a production fraud system.

## Results

LightGBM trained on 11 months of transactions and tested on the **next 2½ months, which it never saw**
(126,621 transactions, 809 fraudulent):

| Model | PR-AUC | ROC-AUC | Recall @ precision ≥ 0.8 |
|---|---|---|---|
| **LightGBM** (deployed, `lgbm-v2`) | **0.970** | 0.9997 | 0.949 |
| Random forest | 0.962 | 0.9995 | 0.943 |
| Logistic regression (baseline) | 0.380 | 0.9842 | 0.000 |
| Isolation forest (unsupervised) | 0.298 | 0.9472 | 0.001 |

Scores are **calibrated probabilities**: a score of 0.4 means roughly a 40% chance of fraud. At the chosen
thresholds on the test months:

| Decision | Transactions | Of which fraud |
|---|---|---|
| ✅ Approve (< 0.7% chance of fraud) | 124,482 | 4 |
| ⚠️ Review (0.7% – 41%) | 1,349 | 76 |
| ⛔ Block (≥ 41%) | 790 | 729 (92% precision) |

- **99.5% of fraud caught** (805 of 809) while flagging 1.7% of transactions.
- Fraud losses on the test months: **$435,735 with no model → $6,762 with it** (missed fraud plus $5 of analyst
  time per false alarm), **98.4% less**.
- Why review at only a 0.7% chance? An average fraud here costs about $540, and a review costs $5, so checking
  a 1-in-150 chance is still worth it.
- API latency (local, with the real model): **p50 38 ms, p95 57 ms** server-side.

<p>
<img src="ml/figures/pr_curves.png" width="49%" alt="Precision-recall curves of the four models on the test months">
<img src="ml/figures/calibration.png" width="40%" alt="Reliability diagram: calibrated scores follow the diagonal">
</p>

Why PR-AUC and not accuracy: only 0.6% of transactions are fraud, so a model that approves everything is
99.4% "accurate". PR-AUC measures how well the model ranks fraud above legitimate transactions.

## Architecture

```mermaid
flowchart LR
    SIM["Simulator<br/>simulator/replay.py"] -->|POST /predict 2–5/s| API
    UI["Streamlit dashboard<br/>frontend/"] -->|/predict · /transactions · /metrics · /predict/batch| API
    subgraph API["FastAPI (api/) on Render"]
        direction TB
        R[routes] --> S["Scorer<br/>api/service.py"]
        S --> F["build_features()<br/>features/build.py"]
        F --> M["LightGBM + SHAP<br/>ml/models/lgbm-v2.joblib"]
        S --> MET["metrics<br/>latency · flag rate · PSI"]
    end
    S <-->|"card history (30 days)<br/>+ prediction log"| DB[("MongoDB Atlas")]
    TRAIN["ml/train.py"] -->|same features/ code| F
    TRAIN --> M
```

1. A transaction arrives at `POST /predict`.
2. The API fetches that card's last 30 days from MongoDB and calls `features.build_features()`, **the same
   function used in training**, so there is no training/serving skew (a parity test checks this).
3. LightGBM gives the score (calibrated into a probability), and SHAP gives the top three reasons. Thresholds
   from `ml/models/thresholds.json` turn the score into a decision.
4. The prediction is logged, which also makes it history for the card's next transaction. Analysts label
   flagged rows in the review queue.
5. If the database is down, the API still scores (without history) and `/health` reports `degraded`. If the
   model file is missing, a placeholder rule scores instead. It never crashes.

## Repository

```
features/     load.py (Sparkov → contract columns), build.py (feature engineering), scoring.py (calibration)
ml/           eda.py, train.py, evaluate.py, common.py · notebooks/ · models/ · figures/ · reports/
api/          FastAPI app: schemas, routes, scoring service, model, repository (Mongo/in-memory), metrics
frontend/     Streamlit dashboard: app.py + views/ (score, live feed, review queue, monitoring, batch)
simulator/    replay.py streams test transactions to the API; sample_batch.csv
tests/        79 pytest tests: schemas, endpoints, batch, metrics, features, model parity, dashboard pages
docs/         api.md, troubleshooting.md, deployment.md, business-plan.md, presentation.md, backend-plan.md
```

## Setup

Requires Python 3.13 (3.12 works too) and git.

```bash
git clone https://github.com/janellecxnn/ml_capstone.git
cd ml_capstone
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # optional: DATABASE_URL (else data stays in memory), API_KEY (else API is open)
```

**Run the API and the dashboard** (two terminals):

```bash
uvicorn api.main:app --reload                 # http://localhost:8000/docs
streamlit run frontend/app.py                 # http://localhost:8501
```

Or both with Docker: `docker compose up --build`.

**Stream live transactions** (needs the dataset, see below):

```bash
python -m simulator.replay --rate 3           # add --seed-db to pre-load 30 days of card history into MongoDB
```

**Tests and lint** (no database or secrets needed):

```bash
pytest -q
ruff check .
```

### Dataset and retraining

[Sparkov credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (CC0, synthetic).
Download `fraudTrain.csv` and `fraudTest.csv` into `ml/data/` (gitignored), then:

```bash
python -m ml.eda         # charts → ml/figures/, summary → ml/reports/eda_summary.json
python -m ml.train       # 4 models + thresholds → ml/models/  (~5 min)
python -m ml.evaluate    # test metrics, figures → ml/reports/, ml/figures/
```

The committed model was trained on the Hugging Face mirror
`santosh3110/credit_card_fraud_transactions` (`credit_card_fraud_transactions.csv`), which is Kaggle's
`fraudTrain.csv` after a trip through Excel: the first 1,048,575 rows (Jan 2019 – Mar 2020), with card numbers
rounded. `features/load.py` repairs it (exact times from `unix_time`, card IDs rebuilt from the card holder) and
uses the Kaggle files instead whenever they are in `ml/data/`.

## ML details

- **Split:** by time, never randomly. Train Jan–Nov 2019 (778k rows), validation Dec 2019 (calibration,
  thresholds, early stopping), test Jan–Mar 2020.
- **Training rows:** only transactions whose card has some 30-day history. In Sparkov, every card that first
  appears after January 2019 starts with fraud (53 of 53 such transactions), so a model trained on everything
  learns "new card = fraud". Leaving those 952 rows out halves the share of legitimate transactions that would be
  *blocked* just for coming from a new card (0.27% → 0.14%), at no cost in PR-AUC. New cards are still scored, on
  amount, time, category and distance.
- **Features** (`features/build.py`): amount; hour, day of week, weekend; the card's transaction count and mean
  amount over the previous 1 h and 24 h; count over 30 days; `amount_vs_avg` (amount ÷ 30-day average);
  customer–merchant distance (haversine); `is_new_merchant` (not used in 30 days); category one-hot. Window
  features only look at transactions strictly before the current one, so there is no leakage, and they are
  computed the same way for one transaction in the API as for a million in training.
- **Imbalance:** class weights (`balanced` for logistic regression and random forest; LightGBM
  `scale_pos_weight` = √(legit/fraud) ≈ 13, chosen over the full ratio on validation PR-AUC). No oversampling.
- **Calibration:** class weights inflate LightGBM's raw scores. Platt scaling fitted on the validation month
  (`features/scoring.py`) maps them to probabilities without changing the ranking. Expected calibration error on
  the test months falls from 0.0026 to 0.00006.
- **Thresholds** (cost model on the validation month, on calibrated scores): a missed fraud costs its amount, a
  false alarm costs $5 of analyst time. The review threshold minimises that cost; the block threshold is the
  lowest score at which ≥ 90% of blocked transactions are fraud.
- **Explanations:** SHAP (TreeSHAP) values per prediction, top three by absolute impact. Globally, the amount,
  30-day count, 24-hour mean amount, hour and category matter most.
- **Monitoring:** PSI of recent scores against validation scores flags drift.
- Full walk-through: [ml/notebooks/01_eda_and_model_comparison.ipynb](ml/notebooks/01_eda_and_model_comparison.ipynb).

<p>
<img src="ml/figures/eda_fraud_by_hour.png" width="49%" alt="Fraud rate by hour of day">
<img src="ml/figures/eda_amount_distribution.png" width="49%" alt="Amount distribution of fraud vs legitimate">
</p>

## API

| Method | Path | |
|---|---|---|
| POST | `/predict` | one transaction → score, decision, top_reasons |
| POST | `/predict/batch` | CSV upload → scored CSV |
| GET | `/health` | status, model version, DB status, uptime |
| GET | `/metrics` | request count, p50/p95 latency, flag rate, drift (PSI) |
| GET | `/transactions` | recent predictions (live feed, review queue) |
| PATCH | `/transactions/{id}` | analyst label: fraud / not_fraud |

When the server has `API_KEY` set, the scoring and transaction endpoints need an `X-API-Key` header (the
dashboard and simulator send it from their own `API_KEY` setting). `/health`, `/metrics` and `/docs` stay open.

Request/response examples: [docs/api.md](docs/api.md). Problems: [docs/troubleshooting.md](docs/troubleshooting.md).

## Limitations

- Synthetic data: real fraud patterns are messier and change faster. The model would need retraining on the
  client's own labelled data, which the review queue collects.
- Cards with **no history** still score somewhat higher than established ones (1.5% vs 1.1% of legitimate
  transactions flagged for review), partly because "has the card been active" is genuinely informative. A real
  deployment should watch new-customer outcomes separately.
- The API key is one shared secret: enough to stop casual abuse of a public demo, not per-client access control
  or rate limiting.
- `/metrics` counters are per API process and reset on restart (the database keeps every prediction).
- The free hosting tiers sleep when idle: the first request can take ~1 minute.

## Team

| Role | Owns |
|---|---|
| A · ML | data, features, models, evaluation, SHAP (`features/`, `ml/`) |
| B · Backend & data | API, database, simulator, tests (`api/`, `simulator/`, `tests/`) |
| C · Frontend & DevOps | dashboard, Docker, CI, deployment, README, deck (`frontend/`, `.github/`) |

Business case: [docs/business-plan.md](docs/business-plan.md) · Presentation outline: [docs/presentation.md](docs/presentation.md)

MIT licence. See [LICENSE](LICENSE).
