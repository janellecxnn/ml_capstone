# Real-time fraud detection

**NUS Fintech Society ML/AI Capstone, Dec 2026.** A fraud scoring API and analyst dashboard. Every card
transaction gets a **risk score**, a **decision** (approve / review / block) and the **top three reasons**
it was flagged, in well under 300 ms.

| | |
|---|---|
| 🖥️ Live dashboard | `https://<your-app>.streamlit.app` *(add after deploying, see [docs/deployment.md](docs/deployment.md))* |
| ⚙️ Live API (Swagger docs) | https://fraud-detection-api-rnjk.onrender.com/docs (health: [/health](https://fraud-detection-api-rnjk.onrender.com/health); free plan, the first request after 15 idle minutes takes ~50 s) |
| 📈 Uptime status | `https://stats.uptimerobot.com/<your-page>` |

> ⚠️ Student project trained on **synthetic** data. Not financial advice and not a production fraud system.

## Results

The model comparison is in the notebook
[`ml/notebooks/fraud_pipeline.ipynb`](ml/notebooks/fraud_pipeline.ipynb).
Models are trained on 11 months, tuned and given their cut-offs on the next month, and tested on the
**following 2½ months, which they never saw**:

| Split | Period | Transactions | Frauds |
|---|---|---|---|
| Train | Jan–Nov 2019 | 783,790 | 4,628 |
| Validation | Dec 2019 | 141,060 | 592 |
| Test | Jan–Mar 2020 | 123,725 | 786 |

Test results at the usual 0.5 cut-off:

| Model | PR-AUC | False positives | False negatives |
|---|---|---|---|
| **LightGBM** | **0.970** | 21 | 111 |
| Random forest | 0.948 | 11 | 171 |
| Isolation forest (unsupervised) | 0.467 | 812 | 337 |
| Logistic regression | 0.367 | 42 | 711 |

- **LightGBM is the best model**, and random forest is close behind. Logistic regression cannot capture how
  fraud depends on amount, hour, merchant and recent card activity together. The isolation forest finds unusual
  transactions, but many unusual transactions are legitimate.
- **Tuning helped a little.** A grid search (trees, leaves, fraud weight) lifted validation PR-AUC from 0.962 to
  0.966 and test PR-AUC from 0.970 to 0.973. Counting each fraud as 13 transactions (`scale_pos_weight`) cut the
  missed frauds from 111 to 73 but raised the false alarms from 21 to 48.
- **The cut-off is a business choice.** On the tuned model, lowering it from 0.5 to 0.05 catches 51 more frauds
  at the price of 236 more false alarms; raising it to 0.9 leaves only 7 false alarms but misses 133 frauds.

At the chosen cut-offs on the test months (tuned LightGBM):

| Decision | Transactions | Of which fraud |
|---|---|---|
| ✅ Approve (score < 0.02) | 122,459 | 14 |
| ⚠️ Review (0.02 – 0.58) | 522 | 67 |
| ⛔ Block (≥ 0.58) | 744 | 705 (95% precision) |

- **98.2% of fraud caught** (772 of 786) while flagging 1.0% of transactions.
- Fraud losses on the test months: **$418,802 with no model → $4,795 with it** (missed fraud plus $5 of analyst
  time per false alarm), **98.9% less**.

Why PR-AUC and not accuracy: only 0.6% of transactions are fraud, so a model that approves everything is
99.4% "accurate". PR-AUC measures how well the model ranks fraud above legitimate transactions.

**This is the model the API serves:** `ml/models/fraud_model_sparkov.pkl` (version `lgbm-sparkov-nb`), with the
cut-offs above in `ml/models/thresholds-sparkov.json`. The API rebuilds the notebook's features
(`notebook_features()` in `api/model.py`) from the card's last 30 days in MongoDB and adds SHAP reasons. Run over
the dataset, that code reproduces the notebook's test results exactly (PR-AUC 0.973, 772 of 786 frauds caught).
Because the API sees 30 days of history rather than the card's whole past, 99.5% of decisions are identical; the
rest lean towards review (slightly more fraud caught, a few more reviews).

**Live load test (13 Dec, Render free plan + MongoDB Atlas, both Singapore):** 200 transactions at 5 per second
with 30 days of card history pre-loaded: **0 errors, 16 of 16 frauds caught**, server-side latency **p50 128 ms,
p95 194 ms** (round trip p50 192 ms, p95 297 ms). Target: p95 under 300 ms.

### Alternative model: `lgbm-v2`

The API can also serve `ml/models/lgbm-v2.joblib` (set `MODEL_PATH=ml/models/lgbm-v2.joblib` and
`THRESHOLDS_PATH=ml/models/thresholds.json`), trained by `ml/train.py` with the shared `features/` code (rolling
1 h / 24 h / 30-day card features) and with SHAP reasons.
Same split idea, test months 126,621 transactions with 809 frauds:

| Model | PR-AUC | ROC-AUC | Recall @ precision ≥ 0.8 |
|---|---|---|---|
| **LightGBM** (`lgbm-v2`) | **0.970** | 0.9997 | 0.949 |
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

The two models agree on the ranking (LightGBM first, random forest close, logistic regression and isolation
forest far behind) and on the size of the benefit. The scores differ slightly because the notebook builds its
card-history features directly in pandas, while the API uses the shared module.

<p>
<img src="ml/figures/pr_curves.png" width="49%" alt="Precision-recall curves of the four models on the test months">
<img src="ml/figures/calibration.png" width="40%" alt="Reliability diagram: calibrated scores follow the diagonal">
</p>

## Architecture

```mermaid
flowchart LR
    SIM["Simulator<br/>simulator/replay.py"] -->|POST /predict 2–5/s| API
    UI["Streamlit dashboard<br/>frontend/"] -->|/predict · /transactions · /metrics · /predict/batch| API
    subgraph API["FastAPI (api/) on Render"]
        direction TB
        R[routes] --> S["Scorer<br/>api/service.py"]
        S --> F["notebook_features()<br/>api/model.py"]
        F --> M["LightGBM pipeline + SHAP<br/>ml/models/fraud_model_sparkov.pkl"]
        S --> MET["metrics<br/>latency · flag rate · PSI"]
    end
    S <-->|"card history (30 days)<br/>+ prediction log"| DB[("MongoDB Atlas")]
    TRAIN["ml/notebooks/fraud_pipeline.ipynb"] -->|same feature definitions| F
    TRAIN --> M
```

1. A transaction arrives at `POST /predict`.
2. The API fetches that card's last 30 days from MongoDB and builds **the notebook's features** from them
   (`notebook_features()`, checked against the notebook's own results by a parity test).
3. The notebook's pipeline (median fill, scaling, LightGBM) gives the score, and SHAP gives the top three
   reasons. The cut-offs in `ml/models/thresholds-sparkov.json` turn the score into a decision.
4. The prediction is logged, which also makes it history for the card's next transaction. Analysts label
   flagged rows in the review queue.
5. If the database is down, the API still scores (without history) and `/health` reports `degraded`. If the
   model file is missing, a placeholder rule scores instead. It never crashes.

## Repository

```
features/     load.py (Sparkov → contract columns), build.py (feature engineering, shared), scoring.py (calibration)
ml/           eda.py, train.py, evaluate.py, common.py · data/ · models/ · figures/ · reports/
ml/notebooks/ fraud_pipeline.ipynb (model comparison, tuning and pickle) · 01_eda_and_model_comparison.ipynb
ml/models/    fraud_model_sparkov.pkl + thresholds-sparkov.json (from the notebook, served) · lgbm-v2.joblib + thresholds.json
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

### Model notebook

`ml/notebooks/fraud_pipeline.ipynb` runs the whole modelling pipeline in seven steps:
loading and cleaning, EDA, train/validation/test split by time, preprocessing, training four models,
evaluation with confusion matrices, and tuning with a pickle. It needs `fraudTrain.csv` in `ml/data/` and uses
only `pandas`, `numpy`, `matplotlib`, `scikit-learn` and `lightgbm`. If any is missing from
`requirements.txt`, add it.

1. Open the notebook from `ml/notebooks/` (its paths are relative to that folder) and use **Run All**. It takes
   about 5 minutes.
2. It saves the tuned pipeline to `ml/models/fraud_model_sparkov.pkl`. Load it with `pickle.load` and call
   `predict_proba` on the 23 feature columns (amount, hour, day of week, distance, card-history features and the
   merchant category as 0/1 columns). Card-history features such as `prev_amount` must be built the same way
   as in the notebook before predicting.

## ML details

- **Split:** by time, never randomly. Train Jan–Nov 2019 (778k rows), validation Dec 2019 (calibration,
  thresholds, early stopping), test Jan–Mar 2020. A random split lets the model learn from the future and
  flatters the scores.
- **Training rows:** only transactions whose card has some 30-day history. In Sparkov, every card that first
  appears after January 2019 starts with fraud (53 of 53 such transactions), so a model trained on everything
  learns "new card = fraud". Leaving those 952 rows out halves the share of legitimate transactions that would be
  *blocked* just for coming from a new card (0.27% → 0.14%), at no cost in PR-AUC. New cards are still scored, on
  amount, time, category and distance.
- **Features, deployed model** (`features/build.py`): amount; hour, day of week, weekend; the card's transaction count and mean
  amount over the previous 1 h and 24 h; count over 30 days; `amount_vs_avg` (amount ÷ 30-day average);
  customer–merchant distance (haversine); `is_new_merchant` (not used in 30 days); category one-hot. Window
  features only look at transactions strictly before the current one, so there is no leakage, and they are
  computed the same way for one transaction in the API as for a million in training.
- **Features, notebook:** amount, hour, day of week, distance, the number of earlier transactions on the card,
  the amount compared with the card's usual amount, the amounts of the card's last two transactions, the hours
  since the last transaction, and the merchant category as 0/1 columns (23 in all). They also look only at the
  past. Gaps for a card's first transactions are filled with the median, and numbers are scaled, inside every
  model's pipeline.
- **What drives the score (notebook):** the amount of the card's previous transaction (41% of LightGBM's
  importance), the current amount (33%), the amount two transactions back (10%) and the hour (5%). A large
  purchase straight after other large purchases on the same card, especially at night, looks like fraud.
  Fraud is concentrated between 10 pm and 4 am (85% of fraud in 23.5% of transactions) and in online shopping,
  online miscellaneous and in-store grocery purchases.
- **Imbalance:** class weights (`balanced` for logistic regression and random forest; LightGBM
  `scale_pos_weight` = √(legit/fraud) ≈ 13, chosen over the full ratio on validation PR-AUC, which the
  notebook's grid search also picked together with 600 trees and 31 leaves). No oversampling.
- **Calibration:** class weights inflate LightGBM's raw scores. Platt scaling fitted on the validation month
  (`features/scoring.py`) maps them to probabilities without changing the ranking. Expected calibration error on
  the test months falls from 0.0026 to 0.00006.
- **Thresholds** (cost model on the validation month, on calibrated scores): a missed fraud costs its amount, a
  false alarm costs $5 of analyst time. The review threshold minimises that cost; the block threshold is the
  lowest score at which ≥ 90% of blocked transactions are fraud. The notebook's tuned model gives review 0.02
  and block 0.58 (served, `ml/models/thresholds-sparkov.json`); `lgbm-v2`'s are in `ml/models/thresholds.json`.
- **Explanations:** SHAP (TreeSHAP) values per prediction, top three by absolute impact. Globally, the amount,
  30-day count, 24-hour mean amount, hour and category matter most. The notebook shows LightGBM's built-in
  importance instead.
- **Monitoring:** PSI of recent scores against validation scores flags drift.
- Full walk-throughs:
  [ml/notebooks/fraud_pipeline.ipynb](ml/notebooks/fraud_pipeline.ipynb)
  and [ml/notebooks/01_eda_and_model_comparison.ipynb](ml/notebooks/01_eda_and_model_comparison.ipynb).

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
- Only 786 frauds in the notebook's test months (809 for the deployed model). Small score differences, such as
  between LightGBM and random forest, can come from chance, so rely on the large gaps.
- Cards with **no history** still score somewhat higher than established ones (1.5% vs 1.1% of legitimate
  transactions flagged for review), partly because "has the card been active" is genuinely informative. A real
  deployment should watch new-customer outcomes separately. In the notebook, a card's first transactions have
  no history and are filled with the median.
- Tuning gave only a small gain (validation PR-AUC 0.962 → 0.966). Extra fraud weight trades missed frauds for
  false alarms, so the cut-offs, not the tuning, decide the balance.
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
