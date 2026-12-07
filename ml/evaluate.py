"""Evaluate the saved models on the held-out test months.  Run after train.py:  python -m ml.evaluate

Outputs
- ml/reports/metrics.json      every number in the README / slides
- ml/reports/results.md        the model comparison table (markdown)
- ml/figures/pr_curves.png, confusion_matrix.png, shap_importance.png
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import confusion_matrix, precision_recall_curve

from ml.common import (
    COMPARE_DIR,
    FIGURES_DIR,
    INK,
    INK_2,
    MODEL_COLORS,
    MODEL_VERSION,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    flag_cost,
    load_dataset,
    ranking_metrics,
    save_json,
    style,
    time_split,
)


def main() -> None:
    df, X = load_dataset()
    y_all = df["is_fraud"].to_numpy()
    test = (time_split(df["trans_time"]) == "test").to_numpy()
    X_te, y_te, amt_te = X[test], y_all[test], df.loc[test, "amount"].to_numpy()
    print(f"Test months: {df.loc[test, 'trans_time'].min():%Y-%m-%d} to {df.loc[test, 'trans_time'].max():%Y-%m-%d}"
          f", {test.sum():,} rows, {y_te.sum()} fraud")

    lgbm = joblib.load(MODELS_DIR / f"{MODEL_VERSION}.joblib")
    thresholds = json.loads((MODELS_DIR / "thresholds.json").read_text())
    scores = {
        "Logistic regression": joblib.load(COMPARE_DIR / "logreg.joblib").predict_proba(X_te)[:, 1],
        "Random forest": joblib.load(COMPARE_DIR / "random_forest.joblib").predict_proba(X_te)[:, 1],
        "LightGBM": lgbm.predict_proba(X_te)[:, 1],
        "Isolation forest": -joblib.load(COMPARE_DIR / "isolation_forest.joblib").score_samples(X_te),
    }
    metrics = {name: ranking_metrics(y_te, s) for name, s in scores.items()}

    # Decisions at the chosen thresholds (LightGBM)
    s = scores["LightGBM"]
    review_t, block_t = thresholds["review"], thresholds["block"]
    decision = np.select([s >= block_t, s >= review_t], ["block", "review"], "approve")
    tn, fp, fn, tp = confusion_matrix(y_te, s >= review_t).ravel()
    by_decision = {d: {"count": int((decision == d).sum()), "fraud": int(y_te[decision == d].sum())}
                   for d in ("approve", "review", "block")}
    no_model_cost = float(amt_te[y_te == 1].sum())
    model_cost = flag_cost(y_te, s, amt_te, review_t)
    operating = {
        "review_threshold": review_t, "block_threshold": block_t,
        "confusion_matrix_at_review": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision_flagged": round(tp / (tp + fp), 4), "recall_flagged": round(tp / (tp + fn), 4),
        "flag_rate_pct": round(100 * (s >= review_t).mean(), 3),
        "block_precision": round(float(y_te[s >= block_t].mean()), 4) if (s >= block_t).any() else None,
        "by_decision": by_decision,
        "cost_no_model": round(no_model_cost, 2), "cost_with_model": round(model_cost, 2),
        "cost_saved_pct": round(100 * (1 - model_cost / no_model_cost), 1),
    }

    # Global SHAP importance on a sample of test rows
    rng = np.random.default_rng(SEED)
    sample = X_te.iloc[rng.choice(len(X_te), size=min(5000, len(X_te)), replace=False)]
    shap_values = shap.TreeExplainer(lgbm).shap_values(sample)
    if isinstance(shap_values, list):  # older shap returns [class0, class1]
        shap_values = shap_values[1]
    importance = dict(sorted(zip(sample.columns, np.abs(shap_values).mean(axis=0).round(4).tolist(),
                                 strict=True), key=lambda kv: -kv[1]))

    save_json({"test_rows": int(test.sum()), "test_frauds": int(y_te.sum()), "models": metrics,
               "lightgbm_operating_point": operating, "shap_mean_abs": importance},
              REPORTS_DIR / "metrics.json")
    write_table(metrics, operating)
    plot_pr_curves(y_te, scores, metrics)
    plot_confusion(tn, fp, fn, tp, review_t)
    plot_shap(importance)

    for name, m in metrics.items():
        print(f"  {name:20s} {m}")
    print(f"  LightGBM @ review>={review_t}: precision {operating['precision_flagged']}, "
          f"recall {operating['recall_flagged']}, flags {operating['flag_rate_pct']}% of transactions")
    print(f"  Fraud losses: ${no_model_cost:,.0f} with no model -> ${model_cost:,.0f} with the model "
          f"(incl. $5 per false alarm), {operating['cost_saved_pct']}% saved")


def write_table(metrics: dict, op: dict) -> None:
    lines = ["| Model | PR-AUC | ROC-AUC | Recall @ precision ≥ 0.8 |", "|---|---|---|---|"]
    for name, m in sorted(metrics.items(), key=lambda kv: -kv[1]["pr_auc"]):
        bold = "**" if name == "LightGBM" else ""
        lines.append(f"| {bold}{name}{bold} | {bold}{m['pr_auc']:.3f}{bold} | {m['roc_auc']:.4f} "
                     f"| {m['recall_at_p80']:.3f} |")
    cm = op["confusion_matrix_at_review"]
    lines += [
        "",
        (f"LightGBM at the review threshold ({op['review_threshold']}): "
         f"precision {op['precision_flagged']:.3f}, recall {op['recall_flagged']:.3f}, "
         f"{op['flag_rate_pct']}% of transactions flagged "
         f"(TP {cm['tp']}, FP {cm['fp']}, FN {cm['fn']}, TN {cm['tn']:,})."),
        (f"Fraud cost on the test months: ${op['cost_no_model']:,.0f} with no model vs "
         f"${op['cost_with_model']:,.0f} with the model ({op['cost_saved_pct']}% less)."),
    ]
    (REPORTS_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_pr_curves(y, scores: dict, metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.6))
    for name in ["Logistic regression", "Random forest", "LightGBM", "Isolation forest"]:
        precision, recall, _ = precision_recall_curve(y, scores[name])
        ax.plot(recall, precision, color=MODEL_COLORS[name], linewidth=2,
                label=f"{name} (PR-AUC {metrics[name]['pr_auc']:.3f})")
    ax.axhline(y.mean(), color=INK_2, linewidth=1, linestyle="--")
    ax.text(0.42, y.mean() + 0.015, f"random guess ({100 * y.mean():.2f}% fraud)", color=INK_2, fontsize=9,
            ha="left")
    style(ax, "Precision-recall on the unseen test months", "Recall (share of fraud caught)",
          "Precision (share of flags that are fraud)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(tn, fp, fn, tp, threshold) -> None:
    cells = np.array([[tn, fp], [fn, tp]])
    shade = np.array([["#cce3fd", "#84b9f3"], ["#84b9f3", "#1b64be"]])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 0.97, 0.97, color=shade[i, j]))
            ink = "white" if shade[i, j] == "#1b64be" else INK
            ax.text(j + 0.485, 1 - i + 0.485, f"{cells[i, j]:,}", ha="center", va="center", fontsize=18,
                    color=ink, fontweight="bold")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.485, 1.485], ["Approved", "Flagged"])
    ax.set_yticks([1.485, 0.485], ["Legitimate", "Fraud"])
    ax.tick_params(length=0, colors=INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"LightGBM on test months (flag at score ≥ {threshold})", loc="left", fontsize=12,
                 color=INK, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_shap(importance: dict, top: int = 12) -> None:
    items = list(importance.items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([k for k, _ in items], [v for _, v in items], color=MODEL_COLORS["LightGBM"], height=0.7)
    style(ax, "What drives the model (mean |SHAP value|)", "Average impact on the fraud score (log-odds)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
