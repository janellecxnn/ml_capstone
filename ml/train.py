"""Train the four models, pick thresholds and save the deployable model.  Run:  python -m ml.train

Outputs
- ml/models/lgbm-v2.joblib        the deployed LightGBM model (load: joblib.load(path))
- ml/models/thresholds.json       calibration, review / block cut-offs, model_version, features, reference scores
- ml/models/compare/*.joblib      logistic regression, random forest, isolation forest (gitignored)
- ml/reports/train_summary.json   split dates, chosen hyper-parameters, validation PR-AUC per model
"""
import time
from datetime import UTC, datetime

import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.build import FEATURE_COLUMNS, HISTORY_DAYS
from features.scoring import calibrate
from ml.common import (
    BLOCK_MIN_PRECISION,
    COMPARE_DIR,
    FALSE_ALARM_COST,
    MODEL_VERSION,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    calibration_report,
    fit_platt,
    has_history,
    load_dataset,
    pick_thresholds,
    ranking_metrics,
    save_json,
    time_split,
)


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def fit_lightgbm(X_tr, y_tr, X_val, y_val):
    """Try two class weightings. Keep the gentler one (fewer trees, faster to serve and explain)
    unless the full neg/pos weighting beats it on validation PR-AUC by more than 0.005."""
    neg_pos = float((y_tr == 0).sum() / (y_tr == 1).sum())
    best = None
    for spw in (np.sqrt(neg_pos), neg_pos):
        model = LGBMClassifier(
            n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=spw, random_state=SEED, n_jobs=-1, verbose=-1,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                  callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        pr_auc = ranking_metrics(y_val, model.predict_proba(X_val)[:, 1])["pr_auc"]
        log(f"  LightGBM scale_pos_weight={spw:.1f}: {model.best_iteration_} trees, val PR-AUC {pr_auc}")
        if best is None or pr_auc > best[1] + 0.005:
            best = (model, pr_auc, spw)
    return best


def main() -> None:
    t0 = time.time()
    log("Loading data and building features...")
    df, X = load_dataset()
    y = df["is_fraud"].to_numpy()
    split = time_split(df["trans_time"]).to_numpy()
    in_train, va = split == "train", split == "val"
    tr = in_train & has_history(X)  # see has_history(): avoid learning "new card = fraud"
    X_tr, y_tr, X_val, y_val = X[tr], y[tr], X[va], y[va]
    log(f"  train {tr.sum():,} rows ({y_tr.sum()} fraud; {(in_train & ~tr).sum():,} rows without 30-day "
        f"history left out), val {va.sum():,} rows ({y_val.sum()} fraud)")

    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    val_scores = {}

    log("Logistic regression (baseline)...")
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    logreg.fit(X_tr, y_tr)
    val_scores["Logistic regression"] = logreg.predict_proba(X_val)[:, 1]
    joblib.dump(logreg, COMPARE_DIR / "logreg.joblib")

    log("Random forest...")
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_samples=0.3,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, y_tr)
    val_scores["Random forest"] = rf.predict_proba(X_val)[:, 1]
    joblib.dump(rf, COMPARE_DIR / "random_forest.joblib", compress=3)

    log("Isolation forest (unsupervised: never sees the labels)...")
    iforest = IsolationForest(n_estimators=300, max_samples=4096, random_state=SEED, n_jobs=-1)
    iforest.fit(X_tr)
    val_scores["Isolation forest"] = -iforest.score_samples(X_val)
    joblib.dump(iforest, COMPARE_DIR / "isolation_forest.joblib", compress=3)

    log("LightGBM...")
    lgbm, _, spw = fit_lightgbm(X_tr, y_tr, X_val, y_val)
    val_scores["LightGBM"] = lgbm.predict_proba(X_val)[:, 1]
    joblib.dump(lgbm, MODELS_DIR / f"{MODEL_VERSION}.joblib")

    val_metrics = {name: ranking_metrics(y_val, s) for name, s in val_scores.items()}
    for name, m in val_metrics.items():
        log(f"  val {name:20s} {m}")

    log("Calibrating LightGBM scores on the validation month (Platt scaling)...")
    calibration = fit_platt(val_scores["LightGBM"], y_val)
    lgbm_val = calibrate(val_scores["LightGBM"], calibration)
    cal_before = calibration_report(y_val, val_scores["LightGBM"])
    cal_after = calibration_report(y_val, lgbm_val)
    log(f"  a={calibration['a']}, b={calibration['b']}: Brier {cal_before['brier']} -> {cal_after['brier']}, "
        f"ECE {cal_before['ece']} -> {cal_after['ece']}")

    log("Choosing thresholds on the validation month (calibrated scores)...")
    thresholds = pick_thresholds(y_val, lgbm_val, df.loc[va, "amount"].to_numpy())
    rng = np.random.default_rng(SEED)
    reference = rng.choice(lgbm_val, size=min(2000, len(lgbm_val)), replace=False)
    save_json({
        "model_version": MODEL_VERSION,
        "review": thresholds["review"],
        "block": thresholds["block"],
        "calibration": calibration,
        "feature_columns": FEATURE_COLUMNS,
        "history_days": HISTORY_DAYS,
        "cost_model": {"missed_fraud": "transaction amount", "false_alarm": FALSE_ALARM_COST,
                       "block_min_precision": BLOCK_MIN_PRECISION},
        "reference_scores": [round(float(s), 5) for s in sorted(reference)],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }, MODELS_DIR / "thresholds.json")
    log(f"  review >= {thresholds['review']}, block >= {thresholds['block']}")

    times = df["trans_time"]
    save_json({
        "split": {name: {"from": str(times[split == name].min()), "to": str(times[split == name].max()),
                         "rows": int((split == name).sum()), "frauds": int(y[split == name].sum())}
                  for name in ("train", "val", "test")},
        "training_rows_without_history_excluded": int((in_train & ~tr).sum()),
        "lightgbm": {"trees": int(lgbm.best_iteration_), "scale_pos_weight": round(spw, 2)},
        "calibration": {**calibration, "val_before": cal_before, "val_after": cal_after},
        "thresholds": thresholds,
        "val_metrics": val_metrics,
        "train_seconds": round(time.time() - t0),
    }, REPORTS_DIR / "train_summary.json")
    log(f"Done in {time.time() - t0:.0f}s. Next: python -m ml.evaluate")


if __name__ == "__main__":
    main()
