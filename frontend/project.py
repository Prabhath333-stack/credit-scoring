# =========================================================
# 🎨 FRONTEND: Streamlit Credit Scoring App
# =========================================================
import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Credit Scoring Dashboard", page_icon="💳")
st.title("💳 Credit Scoring Prediction Dashboard")

API_URL = "http://127.0.0.1:8000/predict"

# ---------------------------------------------------------
# Collect User Input
# ---------------------------------------------------------
st.subheader("Enter Applicant Details")

data = {
    "on_time_payment_rate_12m": st.number_input("On-Time Payment Rate (0-1)", 0.0, 1.0, 0.9),
    "days_past_due_max_24m": st.number_input("Max Days Past Due (24m)", 0, 180, 15),
    "avg_payment_lag_days": st.number_input("Average Payment Lag (days)", 0.0, 30.0, 4.0),
    "utilization_ratio": st.number_input("Utilization Ratio (0-1)", 0.0, 1.0, 0.45),
    "num_loans_taken": st.number_input("Number of Loans", 0, 20, 3),
    "avg_loan_size": st.number_input("Average Loan Size", 0.0, 1000000.0, 25000.0),
    "consumption_index": st.number_input("Consumption Index (0-1)", 0.0, 1.0, 0.75),
    "interaction_on_time_consumption": st.number_input("On-Time × Consumption", 0.0, 1.0, 0.675),
    "asset_index": st.number_input("Asset Index (0-1)", 0.0, 1.0, 0.6),
    "household_size": st.number_input("Household Size", 1, 20, 4),
    "loan_amount": st.number_input("Loan Amount", 1000.0, 1000000.0, 12000.0),
    "tenure_months": st.number_input("Tenure (months)", 1, 120, 24),
}

st.write("### Input Summary")
st.dataframe(pd.DataFrame([data]))

# ---------------------------------------------------------
# Predict Button
# ---------------------------------------------------------
if st.button("🔮 Predict Credit Score"):
    with st.spinner("Calculating credit score..."):
        try:
            response = requests.post(API_URL, json=data)
            if response.status_code == 200:
                result = response.json()
                st.success(f"✅ Credit Score: {result['credit_score']}")
                st.info(f"Risk Band: {result['risk_band']}")
                st.caption(f"Confidence: {result['confidence']}")
            else:
                st.error(f"❌ API Error ({response.status_code}): {response.text}")
        except Exception as e:
            st.error(f"🚨 Connection Error: {e}")
