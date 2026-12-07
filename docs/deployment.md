# Deployment and repo setup checklist

The code, Dockerfiles, `render.yaml` and CI are in the repo. These steps need someone's account, so they are
done by hand. Target: **API on Render (Singapore), database on MongoDB Atlas (Singapore), dashboard on
Streamlit Community Cloud.** All free tiers.

## 1. GitHub (repo owner)

- [ ] **Branch protection** on `main`: *Settings → Branches → Add rule* → `main` → *Require a pull request
      before merging* (1 approval) and *Require status checks to pass* → select `test` and `docker` (they appear
      after CI has run once).
- [ ] **Project board**: *Projects → New project → Board*. One issue per task from the team guide, assigned to
      its owner, columns *Todo / In progress / In review / Done*.
- [ ] Merge the open PRs in order: `feat/api-core` → `feat/ml-pipeline` → `feat/backend-real-model` →
      `feat/dashboard-devops` → `docs/readme-business-deck`. Each branch builds on the previous one, so after
      merging one, the next PR shows only its own changes.

## 2. MongoDB Atlas

- [ ] Free M0 cluster in **AWS Singapore (ap-southeast-1)**.
- [ ] *Database Access*: a user with read/write on the `fraud` database.
- [ ] *Network Access*: `0.0.0.0/0` (Render's outgoing IPs change).
- [ ] Copy the `mongodb+srv://...` connection string, add `/fraud` as the database name.
      The API creates its indexes on first connection.

## 3. API on Render

- [ ] Render → *New → Blueprint* → pick this repo. It reads `render.yaml` (Docker, Singapore, free,
      health check `/health`).
- [ ] In the service's *Environment*, set `DATABASE_URL` to the Atlas string (secret, not in git).
- [ ] After the deploy, open `https://<service>.onrender.com/health` and check
      `"model": "real"` and `"db": "ok"`.
- Alternative, Google Cloud Run: `gcloud run deploy fraud-api --source . --region asia-southeast1
  --allow-unauthenticated --set-env-vars DATABASE_URL=...` (the image listens on `$PORT`).

## 4. Dashboard on Streamlit Community Cloud

- [ ] share.streamlit.io → *Create app* → this repo, branch `main`, main file `frontend/app.py`.
- [ ] *Advanced settings → Python 3.13*. It installs `frontend/requirements.txt`.
- [ ] *Secrets*: `API_URL = "https://<service>.onrender.com"`.
- [ ] Open the app. The Overview page should show the API status in green.

## 5. Uptime monitoring

- [ ] uptimerobot.com (free) → *New monitor* → HTTP(s) → `https://<service>.onrender.com/health`, every 5 minutes.
      This also stops Render's free instance from going to sleep.
- [ ] Create a public status page and put its link, the API URL and the dashboard URL at the top of the README.

## 6. Load test (role B, after deploying)

```bash
python -m simulator.replay --url https://<service>.onrender.com --rate 5 --limit 200
```

The summary line prints round-trip p50/p95. Then `GET /metrics` gives server-side p50/p95. Target: p95 under
300 ms. Record both numbers for the slides.

## 7. Before the demo

- [ ] Day before: `python -m simulator.replay --url <api> --seed-db --limit 50` to check the end-to-end path
      (needs `DATABASE_URL` in your local `.env`).
- [ ] 2 minutes before: open `/health` (wakes Render up), open the dashboard.
- [ ] Start `python -m simulator.replay --url <api> --rate 3`, then show *Live feed* → *Review queue* (label a
      couple) → *Monitoring* → *Score a transaction* (use the "Late-night online splurge" preset) → *Batch*
      (sample file).
- [ ] Backup demo video recorded on Dec 13 in case the hosting or Wi-Fi fails.
