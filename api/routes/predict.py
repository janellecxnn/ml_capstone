import io
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from api.deps import ScorerDep, require_api_key
from api.schemas import Prediction, Transaction
from features.load import CONTRACT_COLUMNS, from_sparkov, is_sparkov

router = APIRouter(tags=["predict"], dependencies=[Depends(require_api_key)])
MAX_BATCH_ROWS = 10_000
MAX_BATCH_BYTES = 20 * 1024 * 1024


@router.post("/predict", response_model=Prediction)
def predict(tx: Transaction, scorer: ScorerDep):
    """Score one transaction: risk score, decision and the top reasons."""
    return scorer.score_one(tx)


@router.post(
    "/predict/batch",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/csv": {}}, "description": "The input CSV with score, decision "
                     "and top_reason_1..3 / top_impact_1..3 columns added"}},
)
def predict_batch(scorer: ScorerDep,
                  file: Annotated[UploadFile, File(description="CSV with the contract columns")]):
    """Score a CSV of transactions (max 10,000 rows) and get the scored CSV back.

    Columns: the /predict fields (trans_id is optional). A raw Sparkov file (fraudTest.csv format) is
    also accepted. Customer history comes from the file itself, so include earlier transactions for
    the same cards if you want the time-window features to be meaningful.
    """
    raw = file.file.read(MAX_BATCH_BYTES + 1)
    if len(raw) > MAX_BATCH_BYTES:
        raise HTTPException(413, f"File too large: the limit is {MAX_BATCH_BYTES // 2**20} MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(422, f"Could not read the file as CSV: {e}") from e
    if df.empty:
        raise HTTPException(422, "The CSV has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(422, f"Too many rows ({len(df):,}); the limit is {MAX_BATCH_ROWS:,}.")

    if is_sparkov(df):
        df = from_sparkov(df)
    if "trans_id" not in df.columns:
        df.insert(0, "trans_id", [f"row-{i + 1}" for i in range(len(df))])
    missing = [c for c in CONTRACT_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(422, f"Missing column(s): {missing}. Required: {CONTRACT_COLUMNS}")

    # Validate every row with the same rules as /predict, and say exactly which rows are bad.
    errors, clean = [], []
    for i, row in enumerate(df[CONTRACT_COLUMNS].to_dict("records")):
        try:
            clean.append(Transaction(**row).model_dump())
        except ValidationError as e:
            errors.append({"row": i + 2, "errors": [f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                                                    for err in e.errors()]})
            if len(errors) >= 20:
                break
    if errors:
        raise HTTPException(422, {"message": "Some rows are invalid (row numbers count the header as 1).",
                                  "rows": errors})

    extra = df.drop(columns=CONTRACT_COLUMNS).reset_index(drop=True)
    scored = scorer.score_batch(pd.concat([pd.DataFrame(clean), extra], axis=1))
    buffer = io.StringIO()
    scored.to_csv(buffer, index=False)
    name = (file.filename or "transactions.csv").rsplit(".", 1)[0]
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}_scored.csv"'})
