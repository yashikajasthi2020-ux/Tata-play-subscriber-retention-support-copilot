import pandas as pd
import os

raw_recharges_path = os.path.join(
    "data", "raw", "recharges.csv"
)

raw_subscribers_path = os.path.join(
    "data", "raw", "subscribers.csv"
)

clean_path = os.path.join(
    "data", "clean", "recharges.csv"
)

recharges = pd.read_csv(raw_recharges_path)
subscribers = pd.read_csv(raw_subscribers_path)

print("Original Shape:", recharges.shape)


recharges = recharges.drop_duplicates()


valid_subscribers = subscribers["subscriber_id"].drop_duplicates()

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscribers)
].copy()


recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)


recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"]
    .astype("string")
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.strip(),
    errors="coerce"
)

subscriber_amounts = (
    subscribers.drop_duplicates("subscriber_id")
    .set_index("subscriber_id")["monthly_recharge_inr"]
)

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(subscriber_amounts)
)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)


os.makedirs(os.path.dirname(clean_path), exist_ok=True)

recharges.to_csv(clean_path, index=False)

print("\nRECHARGES CLEANING RESULTS")

print("Final Shape:", recharges.shape)

print("\nStatus Counts:")
print(recharges["status"].value_counts())

print(
    "\nAmounts Rebuilt:",
    invalid_amounts.sum()
)

print(
    "Remaining Missing Amounts:",
    recharges["amount_inr"].isna().sum()
)

print(
    "Successful Recharge Total INR:",
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nCleaned recharges saved successfully.")