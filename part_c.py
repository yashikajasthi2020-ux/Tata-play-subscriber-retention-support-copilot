import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select three clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    results.append({
        "K": k,
        "Inertia": round(kmeans.inertia_, 2),
        "Silhouette Score": round(
            silhouette_score(X_scaled, labels), 3
        )
    })

# Display results
results_df = pd.DataFrame(results)

print("\nK-Means Clustering Results")
print(results_df.to_string(index=False))

import os

# Fit final K-Means model with K=3
kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X_scaled)

# Add segment labels
df["segment_id"] = labels

# Create segment profiles
profile = df.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\nSEGMENT PROFILES")
print(profile.round(3).to_string(index=False))

# Identify Premium and At-Risk segments
premium_id = profile.loc[
    profile["mean_recharge"].idxmax(), "segment_id"
]

risk_id = profile.loc[
    profile["churn_rate"].idxmax(), "segment_id"
]

# Name the remaining segments by mean tenure
remaining = profile[
    ~profile["segment_id"].isin([premium_id, risk_id])
].sort_values("mean_tenure")

segment_names = {
    premium_id: "Premium",
    risk_id: "At-Risk"
}

other_names = ["New & Growing"]

for sid, name in zip(remaining["segment_id"], other_names):
    segment_names[sid] = name

df["segment_name"] = df["segment_id"].map(segment_names)

print("\nSEGMENT NAMES AND ACTIONS")

actions = {
    "Premium": "Offer loyalty rewards and premium upgrades",
    "At-Risk": "Provide retention offers and proactive support",
    "New & Growing": "Encourage engagement and auto-renewal",
    
}

for sid, name in segment_names.items():
    print(name, ":", actions[name])

# Assign a new subscriber manually
new_subscriber = np.array([[4, 15, 520]])

new_scaled = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_id = np.argmin(distances)
predicted_id = kmeans.predict(new_scaled)[0]

print("\nNEW SUBSCRIBER ASSIGNMENT")
print("Distances:", distances)
print("Nearest segment:", segment_names[nearest_id])
print("Nearest distance:", distances[nearest_id])
print("KMeans prediction:", segment_names[predicted_id])
print("Both methods agree:", nearest_id == predicted_id)

# Save segments.csv
os.makedirs("outputs", exist_ok=True)

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv("outputs/segments.csv", index=False)

print("\nsegments.csv saved successfully")
print("Total subscribers:", len(segments))

print("\nCORRELATION MATRIX")

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = df[correlation_features].corr()

print(correlation_matrix.round(3).to_string())

print("\nHIGH CORRELATION PAIRS (Absolute correlation > 0.9)")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        col1 = correlation_features[i]
        col2 = correlation_features[j]
        value = correlation_matrix.loc[col1, col2]

        if abs(value) > 0.9:
            print(col1, "-", col2, ":", round(value, 3))

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

non_churned = df[df["churned"] == 0].copy()

X_spend = non_churned[spend_features]
y_spend = non_churned["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)

print("\nSPEND MODEL DATA SPLIT")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))   

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

print("\nLINEAR REGRESSION RESULTS")
print("Test R2:", round(r2_score(y_test, linear_predictions), 3))
print("MAE:", round(mean_absolute_error(y_test, linear_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, linear_predictions)), 2))

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

print("\nRIDGE REGRESSION RESULTS")
print("Best Alpha:", ridge_grid.best_params_)
print("Best CV R2:", round(ridge_grid.best_score_, 4))
print("Test R2:", round(r2_score(y_test, ridge_predictions), 3))
print("MAE:", round(mean_absolute_error(y_test, ridge_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, ridge_predictions)), 2))

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

print("\nLASSO REGRESSION RESULTS")
print("Best Alpha:", lasso_grid.best_params_)
print("Best CV R2:", round(lasso_grid.best_score_, 4))
print("Test R2:", round(r2_score(y_test, lasso_predictions), 3))
print("MAE:", round(mean_absolute_error(y_test, lasso_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, lasso_predictions)), 2))

lasso_coefficients = best_lasso.named_steps["model"].coef_

print("\nLASSO COEFFICIENTS")

for feature, coefficient in zip(spend_features, lasso_coefficients):
    print(feature, ":", round(coefficient, 6))

zero_features = [
    feature
    for feature, coefficient in zip(spend_features, lasso_coefficients)
    if coefficient == 0
]

print("\nFeatures removed by Lasso:")
print(zero_features)



# ==========================================
# REVENUE AT RISK AND RETENTION PRIORITY
# ==========================================

# Load Part B test scores
test_scores = pd.read_csv("outputs/test_scores.csv")

# Merge subscriber segment and spend features
priority_data = test_scores.merge(
    df[["subscriber_id", "segment_name"] + spend_features],
    on="subscriber_id",
    how="left"
)

# Predict next cycle recharge using Ridge model
priority_data["predicted_next_recharge_inr"] = (
    best_ridge.predict(priority_data[spend_features])
)

# Avoid negative predictions
priority_data["predicted_next_recharge_inr"] = (
    priority_data["predicted_next_recharge_inr"].clip(lower=0)
)

# Calculate revenue at risk
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"] *
    priority_data["predicted_next_recharge_inr"]
)

# Select top 15 subscribers
retention_priority = priority_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Keep required columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save priority list
retention_priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# Display results
print("\nREVENUE AT RISK")
print(
    "Total Revenue at Risk:",
    round(priority_data["revenue_at_risk_inr"].sum(), 2)
)

print("\nTOP 15 RETENTION PRIORITY LIST")
print(retention_priority.to_string(index=False))

print(
    "\nActual churners in Top 15:",
    retention_priority["churned"].sum()
)

print("\nretention_priority.csv saved successfully")

# ==========================================
# STABILITY EXPERIMENT
# ==========================================


stability_coefficients = []

for run in range(5):

    # Take 80% sample from training rows
    sample_indices = X_train.sample(
        frac=0.8,
        random_state=42 + run
    ).index

    X_sample = X_train.loc[sample_indices]
    y_sample = y_train.loc[sample_indices]

    # Linear Regression
    linear_model_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_model_stability.fit(X_sample, y_sample)

    linear_coef = linear_model_stability.named_steps["model"].coef_

    # Ridge Regression
    ridge_model_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=0.01))
    ])

    ridge_model_stability.fit(X_sample, y_sample)

    ridge_coef = ridge_model_stability.named_steps["model"].coef_

    feature_index = list(X_train.columns).index(
        "hours_watched_per_week"
    )

    stability_coefficients.append({
        "Run": run + 1,
        "Linear_Hours_Coefficient": linear_coef[feature_index],
        "Ridge_Hours_Coefficient": ridge_coef[feature_index]
    })

stability_df = pd.DataFrame(stability_coefficients)

print("\nSTABILITY COEFFICIENT RESULTS")
print(stability_df.round(4).to_string(index=False))

print("\nPOPULATION STANDARD DEVIATION")
print(
    stability_df.drop(columns="Run")
    .std(ddof=0)
    .round(4)
)

stability_df.to_csv(
    "outputs/stability_experiment.csv",
    index=False
)

print("\nStability coefficient experiment saved successfully")