import os
import sys
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import logging
from typing import Dict, Any

# Set up logging with more detailed format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# =========================================================
# 🚀 FastAPI App Initialization
# =========================================================
app = FastAPI(
    title="Credit Scoring API",
    description="API for predicting creditworthiness using ML model",
    version="2.0.0"
)

# =========================================================
# 📦 Load Trained Model Safely
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "trained models", "credit_score_model.pkl")

# Initialize model as None
model = None

def load_model() -> bool:
    """Load the ML model safely with error handling"""
    global model
    try:
        logger.info(f"Attempting to load model from: {MODEL_PATH}")
        logger.info(f"Current working directory: {os.getcwd()}")
        
        if not os.path.exists(MODEL_PATH):
            logger.error(f"❌ Model file not found at: {MODEL_PATH}")
            return False
            
        model = joblib.load(MODEL_PATH)
        logger.info(f"✅ Model loaded successfully from {MODEL_PATH}")
        
        # Verify model interface
        if not hasattr(model, 'predict_proba'):
            logger.error("Model doesn't have predict_proba method")
            return False
            
        # Print model info for debugging
        if hasattr(model, 'feature_names_in_'):
            logger.info(f"Model features: {model.feature_names_in_}")
        
        # Try a test prediction
        test_data = pd.DataFrame([{
            "on_time_payment_rate_12m": 0.9,
            "days_past_due_max_24m": 5,
            "avg_payment_lag_days": 2.0,
            "utilization_ratio": 0.4,
            "num_loans_taken": 3,
            "avg_loan_size": 15000,
            "consumption_index": 0.7,
            "interaction_on_time_consumption": 0.63,
            "asset_index": 0.6,
            "household_size": 4,
            "loan_amount": 25000,
            "tenure_months": 24
        }])
        
        prob = model.predict_proba(test_data)
        logger.info(f"Test prediction successful: {prob}")
        return True
        
    except Exception as e:
        logger.exception(f"❌ Error loading model: {str(e)}")
        return False

# Try to load the model at startup
logger.info("Starting model loading process...")
if not load_model():
    logger.error("⚠️ Failed to load model at startup")

# =========================================================
# 📘 Input Schema Definition
# =========================================================
class InputData(BaseModel):
    """Schema for credit score prediction request"""

    on_time_payment_rate_12m: float = Field(..., ge=0, le=1, description="Proportion of on-time payments in the last 12 months (0-1)")
    days_past_due_max_24m: float = Field(..., ge=0, description="Maximum days past due in the last 24 months")
    avg_payment_lag_days: float = Field(..., ge=0, description="Average delay (in days) of payments")
    utilization_ratio: float = Field(..., ge=0, le=1, description="Credit utilization ratio (used/available)")
    num_loans_taken: int = Field(..., ge=0, description="Total number of loans taken by the applicant")
    avg_loan_size: float = Field(..., ge=0, description="Average loan amount across all loans")
    consumption_index: float = Field(..., description="Aggregated index of energy, utility, and mobile usage")
    interaction_on_time_consumption: float = Field(..., description="Interaction term: on_time_payment_rate * consumption_index")
    asset_index: float = Field(..., description="Wealth indicator based on assets owned")
    household_size: int = Field(..., ge=1, description="Number of people in household")
    loan_amount: float = Field(..., ge=0, description="Loan amount applied for")
    tenure_months: int = Field(..., ge=1, description="Loan tenure in months")

    class Config:
        schema_extra = {
            "example": {
                "on_time_payment_rate_12m": 0.92,
                "days_past_due_max_24m": 15,
                "avg_payment_lag_days": 3.2,
                "utilization_ratio": 0.45,
                "num_loans_taken": 4,
                "avg_loan_size": 15000,
                "consumption_index": 0.78,
                "interaction_on_time_consumption": 0.92 * 0.78,
                "asset_index": 0.65,
                "household_size": 4,
                "loan_amount": 50000,
                "tenure_months": 24
            }
        }

# =========================================================
# 🔮 Prediction Endpoint
# =========================================================
@app.post("/predict", summary="Predict Credit Score", tags=["Prediction"])
def predict(data: InputData) -> Dict[str, Any]:
    """
    Predict credit score and risk band based on applicant's data.
    """
    global model
    
    # Check if model is loaded
    if model is None:
        logger.info("Model not loaded, attempting to load...")
        if not load_model():
            logger.error("Failed to load model")
            raise HTTPException(
                status_code=503,
                detail="Model is not available. Please try again later."
            )
    
    try:
        # Convert input to DataFrame
        input_dict = data.dict()
        logger.info("Received input data:")
        for k, v in input_dict.items():
            logger.info(f"  {k}: {v}")
            
        input_df = pd.DataFrame([input_dict])
        logger.info(f"Created DataFrame with shape: {input_df.shape}")
        logger.info(f"DataFrame columns: {input_df.columns.tolist()}")
        
        # Ensure all required features are present
        if hasattr(model, 'feature_names_in_'):
            required_features = model.feature_names_in_
            logger.info(f"Required model features: {required_features}")
            
            missing_cols = set(required_features) - set(input_df.columns)
            if missing_cols:
                msg = f"Missing required features: {missing_cols}"
                logger.error(msg)
                raise HTTPException(status_code=400, detail=msg)
            
            # Reorder columns to match model's expected order
            input_df = input_df[required_features]
            logger.info("Reordered DataFrame columns to match model features")
        
        # Validate data types
        for col in input_df.columns:
            logger.info(f"Column {col} dtype: {input_df[col].dtype}")
        
        # Make prediction
        try:
            logger.info("Making prediction...")
            prob = model.predict_proba(input_df)[:, 1][0]
            credit_score = round(prob * 100, 2)
            logger.info(f"Raw prediction probability: {prob}")
            logger.info(f"Credit score: {credit_score}")
            
            # Risk classification
            if credit_score >= 80:
                risk = "Low Risk (High Eligible)"
            elif credit_score >= 50:
                risk = "Medium Risk (Monitor)"
            else:
                risk = "High Risk (Needs Review)"
            
            response = {
                "credit_score": credit_score,
                "risk_band": risk,
                "confidence": round(prob, 3)
            }
            logger.info(f"Response prepared: {response}")
            return response
            
        except Exception as pred_error:
            logger.exception("Prediction failed")
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed: {str(pred_error)}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during prediction")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

# =========================================================
# 🏠 Root Endpoint
# =========================================================
@app.get("/", tags=["Health"])
def home():
    return {
        "message": "✅ Credit Scoring API is up and running!",
        "docs_url": "/docs",
        "example_endpoint": "/predict"
    }
