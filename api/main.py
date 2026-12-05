import random
import time

from fastapi import FastAPI

from api.schemas import Prediction, Reason, Transaction

app = FastAPI(title="Fraud Detection API", version="0.1.0")
START = time.time()
MODEL_VERSION = "dummy-v0"  # replaced when A's model is plugged in


def decide(score: float) -> str:
    return "block" if score >= 0.8 else "review" if score >= 0.5 else "approve"


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "uptime_s": round(time.time() - START)}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    score = round(random.random(), 3)  # TODO (B): real features + model + SHAP
    return Prediction(
        trans_id=tx.trans_id,
        score=score,
        decision=decide(score),
        top_reasons=[Reason(feature="amount", impact=0.1)],
        model_version=MODEL_VERSION,
    )
