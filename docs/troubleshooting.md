# Troubleshooting

Start with `GET /health`. `issues` usually says what's wrong.

## The API

**`/health` says `"db": "down"`, status `degraded`**
The API can't reach MongoDB. It keeps scoring (without customer history, so scores are less accurate) and
doesn't log predictions. After a failure it skips the database for 30 s (circuit breaker), then tries again.
- Atlas → *Network Access*: allow the host's IP, or `0.0.0.0/0` for Render / Cloud Run (their IPs change).
- Check `DATABASE_URL` (user, password, cluster). Special characters in the password must be URL-encoded
  (`@` → `%40`, `:` → `%3A`).
- Free Atlas clusters pause after long inactivity: open the cluster in Atlas to resume it.
- `DNS ... SRV` / `The DNS query name does not exist` locally: some home routers don't answer SRV lookups. Use
  Atlas's "standard connection string" (`mongodb://host1,host2,host3/...`) instead of `mongodb+srv://` in your
  local `.env`. Hosting providers handle `mongodb+srv://` fine.

**`/health` says `"model": "dummy"`, status `degraded`**
`ml/models/fraud_model_sparkov.pkl` (or the file `MODEL_PATH` names) is missing or can't be loaded, so a placeholder rule is scoring. The log line at
startup says which.
- File missing: it's committed to git. Check that `git pull` worked and that the Dockerfile's `COPY ml/models/...`
  line lists it. Or re-run `ml/notebooks/fraud_pipeline.ipynb` (for `lgbm-v2`: `python -m ml.train`).
- `could not load ... InconsistentVersionWarning` / unpickling errors: the installed scikit-learn / LightGBM
  versions differ from the ones the model was saved with. `pip install -r requirements.txt` (versions are pinned).
  The notebook's `.pkl` was saved with scikit-learn 1.7.2; `api/model.py` (`_upgrade_sklearn_pickle`) adapts it to
  1.9, and `tests/test_notebook_model.py` checks its scores. If you re-save it with 1.9, nothing else changes.
- `Model was trained on different features`: `features/build.py` changed after training. Retrain.

**`401` "Missing or wrong API key"**
The server has `API_KEY` set. Send the same value in the `X-API-Key` header: dashboard → `API_KEY` in Streamlit
secrets; simulator → `--api-key` or `API_KEY` in `.env`; Swagger → **Authorize**. Check for stray spaces or quotes
when copying it. `/health` and `/metrics` never need the key, so they still work.

**`422 Unprocessable Entity`**
Your input broke a rule. `detail[].loc` names the field, `detail[].msg` says why. Common causes:
- `amount` ≤ 0, latitude outside −90..90, longitude outside −180..180
- `trans_time` not ISO 8601 (use `2026-12-09T02:14:00`)
- `cc_num` shorter than 8 characters or containing letters other than `x`
- an extra or misspelt field (`ammount`): unknown fields are rejected on purpose
- batch: a missing column, more than 10,000 rows, or bad rows (listed with their row numbers)

**`503 database_unavailable`** on `/transactions`: those endpoints need the database. See "db down" above.

**`/predict` returns an old answer**: the same `trans_id` was scored before. Repeats return the stored result.
Use a new `trans_id`.

**Scores look off / everything is a "new merchant"**: the card has no history in the database yet. Features
use the card's previous 30 days. Run the simulator with `--seed-db`, or let the stream build history.

**Slow first request on Render (30–60 s)**: free instances sleep after 15 minutes idle. The uptime checker
pinging `/health` keeps it awake. Before a demo, open `/health` a minute ahead.

**Latency higher than expected**: the API and the database should be in the same region (both Singapore).
`/metrics` shows server-side p50/p95. If round-trip time is much higher than that, it's network time.

## The simulator

- `FileNotFoundError: No dataset in ml/data/`: download the data first (README → Setup).
- `API unreachable`: check `--url` and that `/health` responds. On Render, wait for the cold start.
- `--seed-db needs DATABASE_URL`: seeding writes straight to MongoDB, so it needs the same `DATABASE_URL` as
  the deployed API in your local `.env`.
- High PSI on `/metrics` during a replay is expected: the replay over-samples fraud on purpose. Use
  `--fraud-boost 0` for ordinary traffic.
- `401: the API wants an API key`: pass `--api-key <key>` or put `API_KEY=<key>` in `.env`.

## The dashboard

- "The API rejected the API key": set `API_KEY` in the dashboard's secrets to the API's `API_KEY`.
- "API not reachable": set `API_URL` (environment variable, or Streamlit Cloud → *Settings → Secrets*:
  `API_URL = "https://..."`) and check `/health`.
- Live feed / review queue empty: they show logged predictions. Start the simulator or score something.
- The review queue only lists `review` / `block` rows nobody has labelled yet.

## Training

- `MemoryError` building features: close other programs; the full Kaggle data needs about 4 GB of RAM.
- Different numbers from the README: make sure you use the same data file (see `ml/reports/train_summary.json`
  for the split dates and row counts) and the pinned library versions.
