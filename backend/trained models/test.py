import os
import joblib
import pandas as pd

# Load model using absolute path relative to this script
MODEL_PATH = os.path.join(os.path.dirname(__file__), "credit_score_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")
except Exception as e:
    print(f"Failed to load model from {MODEL_PATH}: {e}")
    raise

test_input = pd.DataFrame([{
    "on_time_payment_rate_12m": 0.9,
    "days_past_due_max_24m": 6,
    "avg_payment_lag_days": 2.0,
    "utilization_ratio": 0.4,
    "num_loans_taken": 3,
    "avg_loan_size": 15000,
    "consumption_index": 0.7,
    "interaction_on_time_consumption": 0.63,
    "asset_index": 0.6,
    "household_size": 4,
    "loan_amount": 2500600000,
    "tenure_months": 24
}])

try:
    print("Test input columns:", test_input.columns.tolist())
    print("Prediction probabilities:", model.predict_proba(test_input))
except Exception as e:
    print("Prediction failed:", e)
    raise
