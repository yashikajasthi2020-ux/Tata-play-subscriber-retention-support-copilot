import pandas as pd
import os

raw_path = os.path.join(
    "data", "raw", "subscribers.csv"
)

clean_path = os.path.join(
    "data", "clean", "subscribers.csv"
)

subscribers = pd.read_csv(raw_path)

print("Original Shape:", subscribers.shape)


subscribers = subscribers.drop_duplicates()


city_map = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_map)
)


auto_column = (
    "auto_renew"
    if "auto_renew" in subscribers.columns
    else "auto_renewal"
)

auto_map = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
}

subscribers[auto_column] = (
    subscribers[auto_column]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(auto_map)
)


subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)


invalid_age = ~subscribers["age"].between(10, 100)
subscribers.loc[invalid_age, "age"] = pd.NA


os.makedirs(os.path.dirname(clean_path), exist_ok=True)

subscribers.to_csv(clean_path, index=False)

print("\nCLEANING RESULTS")

print("Final Shape:", subscribers.shape)

print("\nCity Counts:")
print(subscribers["city"].value_counts())

print("\nAuto Renew Counts:")
print(subscribers[auto_column].value_counts())

print("\nMissing Age:", subscribers["age"].isna().sum())

print(
    "Missing Payment Mode:",
    subscribers["payment_mode"].isna().sum()
)

print("Churned Subscribers:", subscribers["churned"].sum())

print("\nCleaned subscribers saved successfully.")