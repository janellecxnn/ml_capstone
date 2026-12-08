"""Exploratory charts for the slides.  Run:  python -m ml.eda

Writes ml/figures/eda_*.png and ml/reports/eda_summary.json.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features.load import load_sparkov
from ml.common import BLUE, FIGURES_DIR, INK_2, ORANGE, REPORTS_DIR, save_json, style, time_split


def main() -> None:
    df = load_sparkov()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    split = time_split(df["trans_time"])

    summary = {
        "rows": len(df),
        "customers": int(df["cc_num"].nunique()),
        "merchants": int(df["merchant"].nunique()),
        "frauds": int(df["is_fraud"].sum()),
        "fraud_rate_pct": round(100 * df["is_fraud"].mean(), 3),
        "date_range": [str(df["trans_time"].min()), str(df["trans_time"].max())],
        "median_amount_legit": round(float(df.loc[df.is_fraud == 0, "amount"].median()), 2),
        "median_amount_fraud": round(float(df.loc[df.is_fraud == 1, "amount"].median()), 2),
    }

    # 1. Fraud rate by hour of day
    by_hour = df.groupby(df["trans_time"].dt.hour)["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(by_hour.index, by_hour.values, color=BLUE, width=0.8)
    style(ax, "Fraud is concentrated late at night (10 pm to 3 am)", "Hour of day", "Fraud rate (%)")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_fraud_by_hour.png", dpi=150)
    plt.close(fig)
    summary["fraud_rate_by_hour_pct"] = by_hour.round(3).to_dict()

    # 2. Fraud rate by category
    by_cat = (df.groupby("category")["is_fraud"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(by_cat.index, by_cat.values, color=BLUE, height=0.7)
    style(ax, "Online shopping and groceries carry the most fraud", "Fraud rate (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    for y, v in enumerate(by_cat.values):
        ax.text(v + 0.03, y, f"{v:.2f}%", va="center", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_fraud_by_category.png", dpi=150)
    plt.close(fig)
    summary["fraud_rate_by_category_pct"] = by_cat.round(3).to_dict()

    # 3. Amount distribution, legit vs fraud (share of each class, log-spaced bins)
    bins = np.logspace(0, np.log10(df["amount"].max() + 1), 50)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, color, name in [(0, BLUE, "Legitimate"), (1, ORANGE, "Fraud")]:
        amounts = df.loc[df.is_fraud == label, "amount"]
        weights = np.full(len(amounts), 100 / len(amounts))
        ax.hist(amounts, bins=bins, weights=weights, histtype="step", linewidth=2, color=color, label=name)
    ax.set_xscale("log")
    style(ax, "Fraudulent transactions are much larger", "Amount ($, log scale)", "Share of class (%)")
    ax.legend(frameon=False, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_amount_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Frauds per month, showing the time-based train / validation / test split
    month = df["trans_time"].dt.to_period("M")
    monthly = df.groupby(month)["is_fraud"].sum()
    month_split = split.groupby(month).first()
    colors = {"train": BLUE, "val": ORANGE, "test": "#00b894"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = [str(m) for m in monthly.index]
    ax.bar(labels, monthly.values, color=[colors[month_split[m]] for m in monthly.index], width=0.75)
    for name, color in [("Train", BLUE), ("Validation", ORANGE), ("Test", "#00b894")]:
        ax.bar([labels[0]], [0], color=color, label=name)
    style(ax, "Time-based split: train on older months, test on the newest", "", "Fraudulent transactions")
    ax.legend(frameon=False, labelcolor=INK_2, ncol=3, loc="upper left")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_time_split.png", dpi=150)
    plt.close(fig)

    counts = split.value_counts().to_dict()
    summary["split_rows"] = {k: int(v) for k, v in counts.items()}
    summary["split_frauds"] = {k: int(df.loc[split == k, "is_fraud"].sum()) for k in counts}
    save_json(summary, REPORTS_DIR / "eda_summary.json")
    print({k: v for k, v in summary.items() if not k.startswith("fraud_rate_by")})


if __name__ == "__main__":
    main()
