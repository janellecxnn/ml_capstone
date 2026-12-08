| Model | PR-AUC | ROC-AUC | Recall @ precision ≥ 0.8 |
|---|---|---|---|
| **LightGBM** | **0.970** | 0.9997 | 0.949 |
| Random forest | 0.962 | 0.9995 | 0.943 |
| Logistic regression | 0.380 | 0.9842 | 0.000 |
| Isolation forest | 0.298 | 0.9472 | 0.001 |

LightGBM at the review threshold (0.0067): precision 0.376, recall 0.995, 1.689% of transactions flagged (TP 805, FP 1334, FN 4, TN 124,478).
Fraud cost on the test months: $435,735 with no model vs $6,762 with the model (98.4% less).
