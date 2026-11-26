
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

from predict import predict_transaction

# Create FastAPI application
app = FastAPI(
    title="Smart Transaction Guard",
    description="Machine Learning Based Credit Card Fraud Detection",
    version="1.0"
)

# Expected 30 transaction features
FEATURES = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


# Request body structure
class TransactionInput(BaseModel):
    features: Dict[str, float]


# Home route
@app.get("/")
def home():
    return {
        "message": "Welcome to Smart Transaction Guard",
        "status": "API is running"
    }


# Health check route
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Random Forest",
        "threshold": 0.4
    }


# Fraud prediction route
@app.post("/predict")
def predict(data: TransactionInput):

    # Check missing features
    missing = set(FEATURES) - set(data.features.keys())

    # Check unexpected features
    extra = set(data.features.keys()) - set(FEATURES)

    if missing or extra:
        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": sorted(missing),
                "unexpected_features": sorted(extra)
            }
        )

    try:
        result = predict_transaction(data.features)
        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
