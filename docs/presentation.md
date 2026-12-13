# Presentation outline (15–20 min + 5 min Q&A)

Slide-by-slide content for the deck. Figures are in `ml/figures/`. Numbers are from `ml/reports/metrics.json`.
Suggested split: C opens and runs the demo, A presents the models, B presents the system and the obstacles.

| # | Slide | Content | Who | Time |
|---|---|---|---|---|
| 1 | Title | "Real-time fraud detection", team names, live link as a QR code | C | 0:30 |
| 2 | The problem | Card fraud at SME fintechs: rules miss fraud *and* block good customers, and can't explain why. 0.6% of transactions are fraud, so accuracy is meaningless | C | 1:00 |
| 3 | What we built | Screenshot of the dashboard. One API call returns a score, a decision and 3 reasons in < 300 ms, plus a review queue, monitoring and batch scoring | C | 1:00 |
| 4 | Architecture | The mermaid diagram from the README: simulator / dashboard → FastAPI → shared `features/` → LightGBM + SHAP ↔ MongoDB | B | 1:30 |
| 5 | The data | Sparkov synthetic data, 1.05M transactions, 965 cards, 0.57% fraud. `eda_fraud_by_hour.png`, `eda_fraud_by_category.png`, `eda_amount_distribution.png`: fraud is large, late-night, online shopping and groceries | A | 1:30 |
| 6 | No peeking at the future | `eda_time_split.png`. Train Jan–Nov 2019, calibration and thresholds on Dec, test Jan–Mar 2020. Why a random split would leak | A | 1:00 |
| 7 | Features | Card behaviour over 1 h / 24 h / 30 days, amount vs the card's usual spend, distance, new merchant, hour, category. Same code in training and in the API | A | 1:00 |
| 8 | What models did we try and how did each do? | Results table + `pr_curves.png`. LightGBM 0.970 PR-AUC vs logistic regression 0.380. Isolation forest without labels: 0.298 | A | 2:00 |
| 9 | From score to decision | `calibration.png`: scores are calibrated, so 0.4 ≈ 40% chance of fraud. Cost model: missed fraud = its amount (~$540 on average), false alarm = $5, so review from a 0.7% chance, block from 41%. Decision table: 99.5% of fraud caught, 1.7% flagged, 92% of blocks are fraud, $436k → $6.8k | A | 2:00 |
| 10 | Why was it flagged? And is it fair to new customers? | `shap_importance.png` + one example transaction with its 3 reasons. The new-card quirk (see obstacles): training only on cards with history halved wrongful blocks of new cards | A | 1:30 |
| 11 | **Live demo** | Simulator streaming → live feed → review queue (label 2) → monitoring → score a "late-night online splurge" → batch upload | C (B drives the simulator) | 4:00 |
| 12 | Engineering for reliability and security | Degrades instead of crashing (DB down → score without history; model missing → fallback), circuit breaker, API key on scoring and transaction endpoints, 84 tests in CI, Docker image smoke-tested in CI, deployed p95 latency 194 ms server-side (0 errors, 16/16 fraud caught in the live load test) | B | 1:30 |
| 13 | Learning points | See below | All | 1:30 |
| 14 | Obstacles | See below | All | 1:00 |
| 15 | Business case | One page from `docs/business-plan.md`: SEA SME fintechs, free tier then $1.50 per 1,000 predictions, competitors, scaling | C | 1:30 |
| 16 | Next steps + thanks | Retrain on review-queue labels, per-client thresholds, drift-triggered retraining. Live links | C | 0:30 |

## Learning points

- **Pick the metric before the model.** With 0.6% fraud, a do-nothing model is 99.4% accurate. PR-AUC and
  recall at fixed precision told us what actually works.
- **Time-based splits are non-negotiable** for transaction data. A random split lets the model see the future.
- **Share feature code between training and serving.** We wrote `build_features()` once and test that the API's
  score equals the offline score for the same transaction.
- **Thresholds are a business decision.** The same model gives very different outcomes at 0.05 and 0.5. A simple
  cost model made the choice explainable.
- **Explanations build trust**: SHAP reasons turned a black-box score into something an analyst can act on.
- **Plan for failure**: the database and the model file will be missing at some point. The API keeps scoring
  and `/health` says what's wrong.

## Obstacles (and what we did)

- **The dataset copy we used had been through Excel**: cut at 1,048,575 rows, card numbers rounded so
  different cards collided, times rounded to the minute. We rebuilt card IDs from card-holder details and exact
  times from `unix_time`, and checked that 965 distinct customers came out.
- **pandas' grouped rolling windows broke on index alignment** (pandas 3). We rewrote the window features with
  sorted arrays and binary search: about 5 s for the whole dataset, and the same function serves a single
  transaction in ~25 ms.
- **The simulator broke the features at first**: replaying weeks of transactions in minutes made every card
  look like it was on a spending spree. The replay now keeps each card's original spacing and shifts all times by
  whole weeks, so hour and weekday stay the same.
- **Heavy class weighting** (`scale_pos_weight` ≈ 170) needed 732 trees for no real gain. √ of that ratio gave
  the same PR-AUC with 211 trees: faster scoring and explanations. Weighting also inflates the scores, which we
  fixed with Platt calibration so thresholds read as real probabilities.
- **The model learned "new card = fraud"**: in Sparkov, all 53 transactions from cards with no history after the
  first month are fraud. We first thought it was the January warm-up; testing showed dropping January made it
  *worse*. Training only on transactions with card history fixed most of it: wrongful blocks of new-looking cards
  halved (0.27% → 0.14%) with no loss in PR-AUC. Some gap remains, and we say so.
- **DNS SRV lookups failed on a home router** for the Atlas `mongodb+srv://` URL. Fixed by using the standard
  connection string locally (in the troubleshooting guide).
- **Version drift between laptop and CI** (Python 3.13 vs 3.11, numpy 2.5 needs ≥ 3.12). Pinned the ML libraries
  and moved CI and Docker to 3.13 so the saved model loads the same everywhere.

## Q&A prep

- *Why is the review threshold only 0.7%?* Scores are calibrated probabilities. A missed fraud costs ~$540, a
  review $5, so a 1-in-150 chance already pays for a look. Blocking needs ≥ 41%, where 92% of blocks are fraud.
- *Is the API secure?* Scoring and transaction endpoints need an API key (shared secret, set on the host).
  A product would add per-client keys, rate limits and audit logs.

- *Why not deep learning?* Tabular data with ~25 features: gradient-boosted trees are the standard, train in
  seconds and explain exactly with TreeSHAP.
- *How would you handle concept drift?* PSI on scores in `/metrics`. Retrain on recent labelled data when it
  crosses 0.25, and compare against the current model before switching.
- *What if fraudsters adapt?* That's why the review queue collects labels. Retrain regularly, and keep simple
  rules as a backstop.
- *Is the latency real?* Server-side p95 is measured in `/metrics`, and the simulator prints round-trip
  p50/p95. Quote the deployed numbers.
- *Privacy?* Card numbers can be sent masked (`4532xxxxxxxx1234`). We don't use names or addresses.
