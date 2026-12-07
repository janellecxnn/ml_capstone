from fastapi import APIRouter

from api.deps import ScorerDep
from api.schemas import Prediction, Transaction

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=Prediction)
def predict(tx: Transaction, scorer: ScorerDep):
    """Score one transaction: risk score, decision and the top reasons."""
    return scorer.score_one(tx)
