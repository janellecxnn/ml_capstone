# Fraud Detection - Part A: Machine Learning Pipeline

One notebook that takes the raw `creditcard.csv` to a saved (pickled) fraud model. Everything is in the notebook (no helper files), and the saved model is a single `.pkl` file. Every result is followed by a short explanation.

## Notebook sections

1. Loading and Data Cleaning
2. EDA
3. Train Test Split (by time)
4. Preprocessing Features (median imputer + scaler)
5. Instantiate and Train Models (baseline, logistic regression, random forest, XGBoost, LightGBM)
6. Predict and Evaluate (PR-AUC and a confusion matrix for every model: false positives and false negatives)
7. Tune and Bundle into a Pipeline and Pickle (grid search, cut-off trade-off table, pickle and reload)

Each code cell starts with a label: 🔵 `method` (modelling or preprocessing step), 🟠 `optimisation` (an attempt to improve the model), 🟢 `test` (a check), ⚪ `setup`, `etl`, `persistence`.

## Files

| File | What it is |
|---|---|
| `fraud_detection_pipeline.ipynb` | The notebook (already run, so the results show on GitHub) |
| `fraud_model.pkl` | The saved model: preprocessing + LightGBM in one pipeline |
| `requirements.txt` | Libraries to install (minimum versions) |
| `requirements-lock.txt` | Exact versions used (use these to avoid pickle version warnings) |

`data/creditcard.csv` is not in the repo (about 150 MB).

## Setup

**1. Python 3.10 or newer.**

**2. Install the libraries** (a virtual environment is recommended):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # or: pip install -r requirements-lock.txt
```

With conda: `conda install -c conda-forge numpy pandas matplotlib scikit-learn xgboost lightgbm jupyterlab`

| Library | Why we need it |
|---|---|
| numpy, pandas | data tables and maths |
| matplotlib | charts |
| scikit-learn | preprocessing, pipelines, cross-validation, grid search, metrics, confusion matrices, logistic regression, random forest |
| xgboost, lightgbm | gradient-boosted tree models |
| jupyterlab, ipykernel, nbconvert | open and run the notebook |

`pickle` is part of Python.

**3. Get the data.** Download `creditcard.csv` from Kaggle ([Credit Card Fraud Detection, mlg-ulb](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) and put it at `data/creditcard.csv`.

**4. Run.**

```bash
jupyter lab                        # open fraud_detection_pipeline.ipynb, then Run > Run All Cells
```

It takes about 4 minutes (most of it is the random forest and the grid search).

## Results (test set = the last 20% of the timeline, 74 frauds, cut-off 0.5)

| Model | Test PR-AUC | False positives | False negatives |
|---|---|---|---|
| LightGBM | 0.804 | 4 | 24 |
| XGBoost | 0.797 | 5 | 21 |
| Random Forest | 0.791 | 2 | 22 |
| Logistic Regression | 0.736 | 4 | 33 |
| Baseline (always "legit") | 0.001 | 0 | 74 |

**Final model** (LightGBM after grid search, saved in `fraud_model.pkl`): test PR-AUC 0.800; 50 of 74 frauds caught, 24 missed, 5 false alarms. With only 74 test frauds, the top three models cannot be told apart reliably.

## Using the saved model

The model expects the 29 feature columns `V1`-`V28` and `Amount` (not `Time` or `Class`):

```python
import pickle, pandas as pd

model = pickle.load(open("fraud_model.pkl", "rb"))

rows = pd.read_csv("data/creditcard.csv").drop(columns=["Time", "Class"]).tail(5)
print(model.predict_proba(rows)[:, 1].round(4))   # fraud probability
print(model.predict(rows))                        # 1 = fraud, 0 = legit
```

## Good to know

* **Only open pickle files you trust.** A pickle can run code when it is loaded.
* **Same library versions:** pickles are tied to the versions that made them, so use `requirements-lock.txt` where the model is loaded.
* **macOS and LightGBM:** if you see a `libomp` error, run `brew install libomp`.
* **Dataset vs the team guide:** this file only has `Time`, `V1`-`V28`, `Amount`. The team guide's API fields (card number, merchant, location) are not in it, so Part B's input must be these 29 columns.
* **Limits:** only 473 frauds in the data, so scores are uncertain; the `V` columns are anonymised, so predictions cannot be explained in business terms.
