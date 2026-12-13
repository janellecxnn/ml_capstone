from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import RepoDep, require_api_key
from api.schemas import LabelUpdate, TransactionRecord

router = APIRouter(tags=["transactions"], dependencies=[Depends(require_api_key)])
DECISIONS = {"approve", "review", "block"}


@router.get("/transactions", response_model=list[TransactionRecord])
def list_transactions(
    repo: RepoDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    decision: Annotated[str | None, Query(description="Comma-separated, e.g. review,block")] = None,
    unlabeled: Annotated[bool, Query(description="Only rows no analyst has labelled yet")] = False,
    since: Annotated[datetime | None, Query(description="Only rows scored at or after this time (UTC)")] = None,
    cc_num: str | None = None,
):
    """Recent predictions, newest first. Used by the live feed and the review queue."""
    decisions = None
    if decision:
        decisions = [d.strip() for d in decision.split(",") if d.strip()]
        bad = set(decisions) - DECISIONS
        if bad:
            raise HTTPException(422, f"Unknown decision(s): {sorted(bad)}. Use approve, review or block.")
    return repo.list(limit=limit, decisions=decisions, unlabeled=unlabeled, since=since, cc_num=cc_num)


@router.patch("/transactions/{trans_id}", response_model=TransactionRecord)
def label_transaction(trans_id: str, body: LabelUpdate, repo: RepoDep):
    """An analyst marks a transaction as fraud or not fraud."""
    record = repo.set_label(trans_id, body.label)
    if record is None:
        raise HTTPException(404, f"No transaction with trans_id '{trans_id}'")
    return record
