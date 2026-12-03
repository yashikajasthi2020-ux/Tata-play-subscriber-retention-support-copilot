import joblib
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

subscribers = pd.read_csv(ROOT / "data/clean/subscribers.csv")
recharges = pd.read_csv(ROOT / "data/clean/recharges.csv")
saved = pd.read_csv(ROOT / "outputs/test_scores.csv")
model = joblib.load(ROOT / "outputs/churn_model.joblib")

CUTOFF = pd.Timestamp("2026-03-31")
START = pd.Timestamp("2025-10-01")

numeric = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]
categorical = ["city", "plan_id", "payment_mode", "auto_renew"]
features = numeric + categorical

subscribers = subscribers.drop_duplicates(
    subset=["subscriber_id"], keep="first"
).copy()

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)
recharges["status"] = (
    recharges["status"].astype("string").str.strip().str.lower()
)

window = recharges[
    recharges["recharge_date"].between(START, CUTOFF, inclusive="both")
].copy()

window["success"] = (window["status"] == "success").astype(int)
window["failed"] = (window["status"] == "failed").astype(int)

summary = window.groupby("subscriber_id").agg(
    n_success_6m=("success", "sum"),
    n_failed_6m=("failed", "sum")
).reset_index()

last_success = (
    window[window["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .rename("last_success_date")
    .reset_index()
)

summary = summary.merge(last_success, on="subscriber_id", how="left")
summary["recency_days"] = (CUTOFF - summary["last_success_date"]).dt.days

data = subscribers.merge(
    summary[["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]],
    on="subscriber_id", how="left"
)

data["n_success_6m"] = data["n_success_6m"].fillna(0)
data["n_failed_6m"] = data["n_failed_6m"].fillna(0)

for col in numeric:
    data[col] = pd.to_numeric(data[col], errors="coerce")

for col in categorical:
    data[col] = data[col].astype(object)
    data[col] = data[col].where(pd.notna(data[col]), np.nan)

data = data.set_index("subscriber_id")
X = data[features]

rows = saved["subscriber_id"].astype(str)
X_test = X.loc[rows]

predictions = model.predict_proba(X_test)[:, 1]

comparison = pd.DataFrame({
    "subscriber_id": rows.values,
    "saved_probability": saved["churn_probability"].values,
    "model_probability": predictions
})

comparison["match"] = (
    comparison["saved_probability"].round(4)
    == comparison["model_probability"].round(4)
)

print("\nMODEL AND TEST SCORES CHECK")
print(comparison.to_string(index=False))
print("\nMatching rows:", int(comparison["match"].sum()), "of", len(comparison))