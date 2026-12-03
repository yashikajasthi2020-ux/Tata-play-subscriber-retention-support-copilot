import pandas as pd
import sqlite3
import os

os.makedirs("data", exist_ok=True)

conn = sqlite3.connect("data/tataplay.db")

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")
subscribers["plan_id"] = subscribers["plan_id"].replace({
    "P01": "P0",
    "P02": "P2",
    "P03": "P3",
    "P04": "P4",
    "P05": "P5",
    "P06": "P6"
})
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

conn.close()

print("Database created successfully.")
print("All three tables stored successfully.")