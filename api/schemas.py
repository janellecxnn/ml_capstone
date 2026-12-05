from pydantic import BaseModel, Field


class Transaction(BaseModel):
    trans_id: str
    cc_num: str
    trans_time: str
    amount: float = Field(gt=0)
    merchant: str
    category: str
    cust_lat: float
    cust_long: float
    merch_lat: float
    merch_long: float


class Reason(BaseModel):
    feature: str
    impact: float


class Prediction(BaseModel):
    trans_id: str
    score: float
    decision: str  # approve | review | block
    top_reasons: list[Reason]
    model_version: str
