from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

from backend.model_loader import load_all_models
from backend.predictor import init_scaler, predict


# --------------------------------------------------
# App init
# --------------------------------------------------
app = FastAPI(title="FraudShield Inference API")

print("[API] Loading models...")
models = load_all_models()

print("[API] Initializing scaler...")
init_scaler()

print("[API] Ready")


# --------------------------------------------------
# Request Schema
# --------------------------------------------------
class Transaction(BaseModel):
    sender: str
    receiver: str
    amount: float
    timestamp: str


# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------
@app.post("/predict")
def predict_fraud(txn: Transaction) -> Dict[str, Any]:
    try:
        if txn.amount <= 0:
            raise ValueError("Amount must be positive")

        if not txn.sender or not txn.receiver:
            raise ValueError("Sender/Receiver required")

        result = predict(models, txn.dict())
        return result

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
