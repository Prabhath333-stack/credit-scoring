# Credit Score Prediction Dashboard

A machine learning-powered dashboard for predicting credit scores using FastAPI and Streamlit.

## Project Structure

```
streamlit_credit_dashboard/
├── backend/
│   ├── app.py              # FastAPI application
│   ├── trained models/     # Model storage
│   └── utils/             # Utility functions
└── frontend/
    └── project.py         # Streamlit dashboard
```

## Features

- Credit score prediction based on multiple financial indicators
- Risk band classification
- Interactive web interface
- RESTful API backend
- Real-time predictions

## Setup

1. Install dependencies:

   ```bash
   pip install fastapi uvicorn pandas scikit-learn streamlit joblib
   ```

2. Start the backend server:

   ```bash
   cd backend
   uvicorn app:app --reload
   ```

3. Start the frontend:

   ```bash
   cd frontend
   streamlit run project.py
   ```

4. Access the dashboard at http://localhost:8502

## API Endpoints

- `GET /`: Health check
- `POST /predict`: Get credit score prediction

## Input Features

- on_time_payment_rate_12m: Payment timeliness in last 12 months
- days_past_due_max_24m: Maximum days past due in 24 months
- avg_payment_lag_days: Average payment delay
- utilization_ratio: Credit utilization
- num_loans_taken: Total number of loans
- avg_loan_size: Average loan amount
- consumption_index: Energy and utility usage index
- asset_index: Wealth indicator
- household_size: Number of household members
- loan_amount: Current loan application amount
- tenure_months: Loan tenure

## Model

Uses a trained machine learning model to predict credit scores and classify risk levels:

- Low Risk (High Eligible): Score ≥ 80
- Medium Risk (Monitor): Score 50-79
- High Risk (Needs Review): Score < 50
