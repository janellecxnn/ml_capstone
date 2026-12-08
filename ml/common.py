"""Helpers shared by ml/eda.py, ml/train.py and ml/evaluate.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from features.build import build_features
from features.load import load_sparkov

MODELS_DIR = Path("ml/models")
COMPARE_DIR = MODELS_DIR / "compare"   # the non-deployed comparison models (gitignored)
REPORTS_DIR = Path("ml/reports")
FIGURES_DIR = Path("ml/figures")

MODEL_VERSION = "lgbm-v1"
SEED = 42

# Cost model used to pick thresholds (see README, "Thresholds").
FALSE_ALARM_COST = 5.0          # analyst time to review a legitimate transaction
BLOCK_MIN_PRECISION = 0.90      # only auto-block when at least 90% of blocks are real fraud

# Chart palette (validated categorical order; see the dataviz reference palette).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"Logistic regression": BLUE, "Random forest": ORANGE,
                "LightGBM": AQUA, "Isolation forest": YELLOW}


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw transactions (contract columns + is_fraud) and their features, row-aligned."""
    df = load_sparkov()
    return df, build_features(df)


def time_split(times: pd.Series, train_frac: float = 0.70, val_frac: float = 0.15) -> pd.Series:
    """Label each row train / val / test by calendar month, oldest months first.

    Never a random split: the model must be judged on months it has never seen."""
    month = times.dt.to_period("M")
    share = month.value_counts(normalize=True).sort_index().cumsum()
    train_end = share[share >= train_frac].index[0]
    val_end = share[share >= train_frac + val_frac].index[0]
    if val_end == train_end:
        val_end = share.index[min(len(share) - 2, list(share.index).index(train_end) + 1)]
    return pd.Series(np.select([month <= train_end, month <= val_end], ["train", "val"], "test"),
                     index=times.index)


def recall_at_precision(y, scores, min_precision: float = 0.8) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def ranking_metrics(y, scores) -> dict:
    return {
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "recall_at_p80": round(recall_at_precision(y, scores, 0.8), 4),
    }


def flag_cost(y, scores, amounts, threshold: float) -> float:
    """$ cost of flagging everything >= threshold: missed fraud costs its amount,
    every false alarm costs FALSE_ALARM_COST of review time."""
    y, scores, amounts = np.asarray(y), np.asarray(scores), np.asarray(amounts)
    flagged = scores >= threshold
    missed = amounts[(y == 1) & ~flagged].sum()
    false_alarms = ((y == 0) & flagged).sum()
    return float(missed + FALSE_ALARM_COST * false_alarms)


def pick_thresholds(y, scores, amounts) -> dict:
    """review = the cheapest flag threshold under the cost model;
    block = the lowest threshold (>= review) whose precision is at least BLOCK_MIN_PRECISION."""
    y, scores = np.asarray(y), np.asarray(scores)
    grid = np.unique(np.round(np.quantile(scores, np.linspace(0.90, 0.99999, 2000)), 4))
    costs = [flag_cost(y, scores, amounts, t) for t in grid]
    review = float(grid[int(np.argmin(costs))])

    block = 1.0
    for t in grid[grid >= review]:
        flagged = scores >= t
        if flagged.sum() >= 20 and y[flagged].mean() >= BLOCK_MIN_PRECISION:
            block = float(t)
            break
    return {"review": round(review, 4), "block": round(max(block, review), 4),
            "review_cost_on_val": round(min(costs), 2)}


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Recessive axes: no top/right spines, light horizontal grid, text in text inks."""
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
