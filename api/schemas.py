"""Pydantic models: the API contract. Change only after telling the team."""
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Decision = Literal["approve", "review", "block"]
Label = Literal["fraud", "not_fraud"]

EXAMPLE_TX = {
    "trans_id": "abc123",
    "cc_num": "4532xxxxxxxx1234",
    "trans_time": "2026-12-09T02:14:00",
    "amount": 842.50,
    "merchant": "fraud_Kirlin and Sons",
    "category": "shopping_net",
    "cust_lat": 1.3521, "cust_long": 103.8198,
    "merch_lat": 1.2903, "merch_long": 103.8519,
}


class Transaction(BaseModel):
    """One incoming transaction (the /predict input)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_TX]})

    trans_id: str = Field(min_length=1, max_length=64)
    cc_num: str = Field(pattern=r"^[0-9xX*]{8,19}$", description="Card number, digits or masked with x")
    trans_time: datetime
    amount: float = Field(gt=0, le=1_000_000)
    merchant: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=50)
    cust_lat: float = Field(ge=-90, le=90)
    cust_long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    @field_validator("cc_num", "trans_id", mode="before")
    @classmethod
    def numbers_to_str(cls, v):
        # Sparkov's cc_num loads as an int in pandas; accept it and store as text
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v

    @field_validator("trans_time")
    @classmethod
    def to_naive_utc(cls, v: datetime) -> datetime:
        # Store every time the same way: no timezone, UTC. MongoDB returns naive datetimes anyway.
        if v.tzinfo is not None:
            v = v.astimezone(UTC).replace(tzinfo=None)
        return v


class Reason(BaseModel):
    feature: str
    impact: float


class Prediction(BaseModel):
    """The /predict response."""

    trans_id: str
    score: float = Field(ge=0, le=1)
    decision: Decision
    top_reasons: list[Reason]
    model_version: str


class TransactionRecord(Prediction):
    """A logged prediction, as returned by GET /transactions."""

    cc_num: str
    trans_time: datetime
    amount: float
    merchant: str
    category: str
    cust_lat: float
    cust_long: float
    merch_lat: float
    merch_long: float
    latency_ms: float
    scored_at: datetime
    label: Label | None = None
    labeled_at: datetime | None = None


class LabelUpdate(BaseModel):
    """PATCH /transactions/{trans_id} body: an analyst's verdict."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"label": "fraud"}]})

    label: Label


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    model: Literal["real", "dummy"]
    db: Literal["ok", "down", "memory"]
    uptime_s: int
    issues: list[str] = []
