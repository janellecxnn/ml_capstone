| Model | PR-AUC | ROC-AUC | Recall @ precision ≥ 0.8 |
|---|---|---|---|
| **LightGBM** | **0.971** | 0.9997 | 0.944 |
| Random forest | 0.962 | 0.9995 | 0.943 |
| Logistic regression | 0.381 | 0.9841 | 0.000 |
| Isolation forest | 0.325 | 0.9507 | 0.001 |

LightGBM at the review threshold (0.047): precision 0.474, recall 0.990, 1.335% of transactions flagged (TP 801, FP 889, FN 8, TN 124,923).
Fraud cost on the test months: $435,735 with no model vs $5,626 with the model (98.7% less).
