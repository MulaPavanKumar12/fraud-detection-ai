from pydantic import BaseModel
from typing import List, Dict, Any, Optional


class TransactionInput(BaseModel):
    """
    Matches the Kaggle Credit Card Fraud dataset schema: Time, V1..V28, Amount.
    Extra fields (like a bundled sample's 'label' or the dataset's 'Class') are
    accepted and ignored by the prediction service.
    """

    class Config:
        extra = "allow"


class PredictionResult(BaseModel):
    fraud_probability: float
    prediction: str


class BatchPredictionResult(BaseModel):
    row_index: int
    fraud_probability: float
    prediction: str


class BatchPredictRequest(BaseModel):
    transactions: List[Dict[str, Any]]
    threshold: Optional[float] = 0.5
