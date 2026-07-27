import io
import json
import os

import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException, Query

from app.schemas import BatchPredictRequest
from app.services import model_service

router = APIRouter(prefix="/api/predict", tags=["predict"])

SAMPLE_DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_transactions.json")


@router.post("/csv")
async def predict_csv(file: UploadFile = File(...), threshold: float = Query(0.5, ge=0.0, le=1.0)):
    """
    Upload a CSV with the same columns as the training data (Time, V1..V28,
    Amount, and optionally Class) and get a fraud prediction for every row.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    has_ground_truth = "Class" in df.columns
    rows = df.to_dict(orient="records")

    try:
        predictions = model_service.predict_batch(rows, threshold=threshold)
    except model_service.ModelNotTrainedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if has_ground_truth:
        for i, pred in enumerate(predictions):
            pred["actual"] = "Fraud" if int(df.iloc[i]["Class"]) == 1 else "Legitimate"

    fraud_count = sum(1 for p in predictions if p["prediction"] == "Fraud")

    return {
        "total_transactions": len(predictions),
        "flagged_fraud": fraud_count,
        "has_ground_truth": has_ground_truth,
        "predictions": predictions,
    }


@router.post("/batch")
def predict_batch_json(payload: BatchPredictRequest):
    """Same as /csv but accepts a JSON array of transaction objects."""
    try:
        predictions = model_service.predict_batch(payload.transactions, threshold=payload.threshold)
    except model_service.ModelNotTrainedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    fraud_count = sum(1 for p in predictions if p["prediction"] == "Fraud")
    return {"total_transactions": len(predictions), "flagged_fraud": fraud_count, "predictions": predictions}


@router.post("/transaction")
def predict_single_transaction(transaction: dict, threshold: float = Query(0.5, ge=0.0, le=1.0)):
    """Predict a single transaction, passed as a raw JSON object."""
    try:
        result = model_service.predict_single(transaction, threshold=threshold)
    except model_service.ModelNotTrainedError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


@router.get("/sample-transactions")
def get_sample_transactions():
    """
    Synthetic demo transactions (not real Kaggle data) so the UI can be
    tried out immediately without needing a CSV on hand.
    """
    if not os.path.exists(SAMPLE_DATA_PATH):
        raise HTTPException(status_code=404, detail="No sample transactions bundled.")
    with open(SAMPLE_DATA_PATH) as f:
        return json.load(f)


@router.get("/status")
def model_status():
    return {"model_ready": model_service.is_model_ready()}
