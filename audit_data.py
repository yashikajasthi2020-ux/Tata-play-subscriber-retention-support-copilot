import pandas as pd


subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")


def audit_table(df, name):
    print(f"\n{'=' * 50}")
    print(f"{name} AUDIT")
    print(f"{'=' * 50}")

    print("\nShape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(missing)


audit_table(subscribers, "SUBSCRIBERS")
audit_table(recharges, "RECHARGES")

print("\nExact duplicate rows:")
print("Subscribers:", subscribers.duplicated().sum())
print("Recharges:", recharges.duplicated().sum())

print("\nDistinct subscriber IDs:")
print(subscribers["subscriber_id"].nunique())

print("\nDistinct recharge IDs:")
print(recharges["recharge_id"].nunique())
print("\nRECHARGES ADDITIONAL AUDIT")

numeric_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print("Non-numeric Amounts:", numeric_amounts.isna().sum())

print("Distinct Raw Status Values:", recharges["status"].nunique())

invalid_subscribers = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print("Unknown Subscriber IDs:", invalid_subscribers.sum())
print("\nSUBSCRIBERS ADDITIONAL AUDIT")

# Invalid ages
invalid_ages = ~subscribers["age"].between(10, 100)
print("Ages Outside 10-100:", invalid_ages.sum())

# Unique city spellings
print("Distinct City Spellings:", subscribers["city"].nunique())

# Unique auto-renew spellings
print("Distinct Auto-Renew Spellings:", subscribers["auto_renew"].nunique())