import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# Load trained pipeline (best model)
MODEL_PATH = r"C:\Users\Priya Bhaskar\OneDrive\Documents\project_16_LIC_claim_prediction\Life_Insurance_Claim_Analysis_and_Prediction\app\notebook\artifacts\gradient_boosting_regressor_model.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        final_model_pipeline = pickle.load(f)
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# FastAPI app
app = FastAPI(title="Life Insurance Claim Prediction API", version="1.0")

# -------------------------------
# Pydantic Schemas
# -------------------------------

class ClaimFeatures(BaseModel):
    claims_intimated_amt: float
    claims_pending_start_amt: float
    claims_denied_amt: float
    claims_pending_end_amt: float
    claims_unclaimed_amt: float
    fiscal_year: int
    life_insurer: str
    category: str

class PredictionResponse(BaseModel):
    predictions: List[float]

# -------------------------------
# API Endpoint
# -------------------------------

@app.post("/predict", response_model=PredictionResponse)
def predict(features: List[ClaimFeatures]):
    """
    Predict claims paid amount for given input features.
    Accepts a list of claim feature objects and returns predictions.
    """
    try:
        # Convert list of Pydantic models to DataFrame
        input_df = pd.DataFrame([f.dict() for f in features])

        # Make predictions
        preds = final_model_pipeline.predict(input_df)

        return PredictionResponse(predictions=[float(p) for p in preds])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")