# utils/schema.py
from pydantic import BaseModel

class CreditInput(BaseModel):
    amount: float
    tenure_months: float
    on_time_payment_rate: float
    days_past_due: float
    household_size: float
    avg_monthly_kwh: float
    std_kwh: float
    peak_hours_usage_share: float
    change_pct_last_6m: float
    avg_monthly_topup_amount: float
    median_recharge_interval_days: float
    high_freq_recharge_flag: float
    utility_on_time_rate: float
    avg_bill_amount: float
    last_payment_days_ago: float
