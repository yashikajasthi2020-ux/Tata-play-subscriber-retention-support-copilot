"""
Tata Play Subscriber Retention & Support Copilot
Part B: Churn prediction

Run from the project root:
    python part_b_churn.py

Inputs:
    data/clean/subscribers.csv
    data/clean/recharges.csv

Outputs:
    outputs/churn_model.joblib
    outputs/test_scores.csv
    outputs/part_b_report.txt
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. Paths and settings
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
RECHARGES_FILE = DATA_DIR / "recharges.csv"

CUTOFF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

TARGET = "churned"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------
# 2. Small helper functions
# ---------------------------------------------------------------------


def stop(message):
    raise SystemExit("\nERROR: " + str(message))


def cost_from_predictions(y_true, y_pred):
    """False negative costs INR 1,200; false positive costs INR 300."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return int(1200 * fn + 300 * fp)


def metric_values(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def make_preprocessor():
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(model):
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("model", model),
        ]
    )


def choose_threshold(y_true, probabilities):
    rows = []
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "precision": precision_score(
                    y_true, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_true, predictions, zero_division=0
                ),
                "f1": f1_score(y_true, predictions, zero_division=0),
                "cost_inr": int(1200 * fn + 300 * fp),
            }
        )

    table = pd.DataFrame(rows)
    best_row = table.sort_values(
        ["cost_inr", "threshold"], ascending=[True, False]
    ).iloc[0]
    return float(best_row["threshold"]), table


# ---------------------------------------------------------------------
# 3. Load and validate input files
# ---------------------------------------------------------------------


def main():
    print("Tata Play Part B: churn modelling")
    print("--------------------------------")

    if not SUBSCRIBERS_FILE.exists():
        stop(f"Subscribers CSV not found: {SUBSCRIBERS_FILE}")
    if not RECHARGES_FILE.exists():
        stop(f"Recharges CSV not found: {RECHARGES_FILE}")

    subscribers = pd.read_csv(SUBSCRIBERS_FILE)
    recharges = pd.read_csv(RECHARGES_FILE)

    required_subscriber_columns = [
        "subscriber_id",
        "city",
        "plan_id",
        "tenure_months",
        "age",
        "payment_mode",
        "auto_renew",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "closure_request_logged",
        "next_cycle_recharge_inr",
        "churned",
    ]
    required_recharge_columns = [
        "subscriber_id",
        "recharge_date",
        "status",
    ]

    missing_sub = [
        col for col in required_subscriber_columns
        if col not in subscribers.columns
    ]
    missing_rech = [
        col for col in required_recharge_columns
        if col not in recharges.columns
    ]

    if missing_sub:
        stop("Subscribers CSV is missing columns: " + ", ".join(missing_sub))
    if missing_rech:
        stop("Recharges CSV is missing columns: " + ", ".join(missing_rech))

    # One row per subscriber. The cleaned Part A file should already be unique.
    subscribers = subscribers.drop_duplicates(
        subset=["subscriber_id"], keep="first"
    ).copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )
    recharges["status"] = (
        recharges["status"].astype("string").str.strip().str.lower()
    )

    subscribers[TARGET] = pd.to_numeric(
        subscribers[TARGET], errors="coerce"
    )
    subscribers = subscribers.dropna(subset=[TARGET]).copy()
    subscribers[TARGET] = subscribers[TARGET].astype(int)

    # -----------------------------------------------------------------
    # 4. Build six-month recharge features as of 31 March 2026
    # -----------------------------------------------------------------

    window_recharges = recharges[
        recharges["recharge_date"].between(
            WINDOW_START, CUTOFF_DATE, inclusive="both"
        )
    ].copy()

    window_recharges["is_success"] = (
        window_recharges["status"] == "success"
    ).astype(int)
    window_recharges["is_failed"] = (
        window_recharges["status"] == "failed"
    ).astype(int)

    recharge_summary = (
        window_recharges.groupby("subscriber_id")
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
        )
        .reset_index()
    )

    successful = window_recharges[
        window_recharges["status"] == "success"
    ].copy()

    if len(successful) > 0:
        last_success = (
            successful.groupby("subscriber_id")["recharge_date"]
            .max()
            .rename("last_success_date")
            .reset_index()
        )
        recharge_summary = recharge_summary.merge(
            last_success, on="subscriber_id", how="left"
        )
    else:
        recharge_summary["last_success_date"] = pd.NaT

    recharge_summary["recency_days"] = (
        CUTOFF_DATE - recharge_summary["last_success_date"]
    ).dt.days

    model_data = subscribers.merge(
        recharge_summary[
            ["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
        ],
        on="subscriber_id",
        how="left",
    )

    # No recharge rows means zero successes and zero failures.
    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0)
    )
    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0)
    )
    # recency_days remains missing if there was no successful recharge.

    for col in NUMERIC_FEATURES:
        model_data[col] = pd.to_numeric(
            model_data[col], errors="coerce"
        )

    for col in NUMERIC_FEATURES:
        model_data[col] = pd.to_numeric(
            model_data[col], errors="coerce"
        )

    for col in CATEGORICAL_FEATURES:
        model_data[col] = model_data[col].astype(object)
        model_data[col] = model_data[col].where(
            pd.notna(model_data[col]), np.nan
        )

    X = model_data[FEATURES].copy()
    y = model_data[TARGET].astype(int).copy()
    
        

    X = model_data[FEATURES].copy()
    y = model_data[TARGET].astype(int).copy()

    print(f"Subscribers used: {len(model_data):,}")
    print(f"Churners: {int(y.sum()):,} ({y.mean():.2%})")
    print(f"Feature count before one-hot encoding: {len(FEATURES)}")

    # -----------------------------------------------------------------
    # 5. Split first: test is held out before preprocessing or tuning
    # -----------------------------------------------------------------

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        stratify=y_train_val,
        random_state=42,
    )

    print("\nSplit sizes:")
    print(
        f"Train: {len(X_train)} rows, {int(y_train.sum())} churners"
    )
    print(
        f"Validation: {len(X_val)} rows, {int(y_val.sum())} churners"
    )
    print(
        f"Test: {len(X_test)} rows, {int(y_test.sum())} churners"
    )

    # -----------------------------------------------------------------
    # 6. Demonstrate target leakage on validation only
    # -----------------------------------------------------------------

    print("\nLeakage demonstration (Random Forest, validation set):")

    leaky_features = FEATURES + [
        "closure_request_logged",
        "next_cycle_recharge_inr",
    ]
    X_leaky = model_data[leaky_features].copy()

    # A separate preprocessor for the leakage demonstration.
    leaky_numeric = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_categorical = CATEGORICAL_FEATURES + ["closure_request_logged"]

    leaky_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                leaky_numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                leaky_categorical,
            ),
        ]
    )

    Xlv_train, Xlv_val, _, _ = train_test_split(
        X_leaky,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    # Use the same row positions as the official holdout split.
    # Re-create the split indices so the leakage comparison is consistent.
    all_indices = np.arange(len(model_data))
    trainval_idx, test_idx = train_test_split(
        all_indices, test_size=0.20, stratify=y, random_state=42
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=0.25,
        stratify=y.iloc[trainval_idx],
        random_state=42,
    )
    X_leak_train = X_leaky.iloc[train_idx]
    X_leak_val = X_leaky.iloc[val_idx]
    y_leak_train = y.iloc[train_idx]
    y_leak_val = y.iloc[val_idx]

    leak_model = Pipeline(
        [
            ("preprocess", leaky_preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    leak_model.fit(X_leak_train, y_leak_train)
    leak_pred = leak_model.predict(X_leak_val)
    leak_metrics = metric_values(y_leak_val, leak_pred)

    clean_demo = make_pipeline(
        RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        )
    )
    clean_demo.fit(X_train, y_train)
    clean_pred = clean_demo.predict(X_val)
    clean_metrics = metric_values(y_val, clean_pred)

    print(
        "With leakage: "
        f"accuracy={leak_metrics['accuracy']:.3f}, "
        f"churn_F1={leak_metrics['f1']:.3f}"
    )
    print(
        "Without leakage: "
        f"accuracy={clean_metrics['accuracy']:.3f}, "
        f"churn_F1={clean_metrics['f1']:.3f}"
    )

    # -----------------------------------------------------------------
    # 7. Baseline and simple models
    # -----------------------------------------------------------------

    print("\nBaseline and simple models:")

    majority_pred = np.zeros(len(y_val), dtype=int)
    majority_metrics = metric_values(y_val, majority_pred)
    print(
        "Majority baseline: "
        f"accuracy={majority_metrics['accuracy']:.3f}, "
        f"churn_F1={majority_metrics['f1']:.3f}"
    )

    lr_simple = make_pipeline(LogisticRegression(max_iter=1000))
    lr_simple.fit(X_train, y_train)
    lr_simple_pred = lr_simple.predict(X_val)
    lr_simple_metrics = metric_values(y_val, lr_simple_pred)
    print("Logistic Regression validation:", lr_simple_metrics)

    tree_simple = make_pipeline(DecisionTreeClassifier(random_state=42))
    tree_simple.fit(X_train, y_train)
    tree_train_pred = tree_simple.predict(X_train)
    tree_val_pred = tree_simple.predict(X_val)
    print(
        "Unrestricted Decision Tree: "
        f"train_accuracy={accuracy_score(y_train, tree_train_pred):.3f}, "
        f"validation_F1={f1_score(y_val, tree_val_pred, zero_division=0):.3f}"
    )

    rf_simple = make_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    )
    rf_simple.fit(X_train, y_train)
    rf_train_pred = rf_simple.predict(X_train)
    rf_val_pred = rf_simple.predict(X_val)
    print(
        "Default Random Forest: "
        f"train_accuracy={accuracy_score(y_train, rf_train_pred):.3f}, "
        f"validation_F1={f1_score(y_val, rf_val_pred, zero_division=0):.3f}"
    )

    print("\nDecision Tree depth comparison:")
    depth_rows = []
    for depth in range(1, 11):
        depth_model = make_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=42)
        )
        depth_model.fit(X_train, y_train)
        train_accuracy = accuracy_score(
            y_train, depth_model.predict(X_train)
        )
        val_f1 = f1_score(
            y_val, depth_model.predict(X_val), zero_division=0
        )
        depth_rows.append(
            {
                "max_depth": depth,
                "train_accuracy": train_accuracy,
                "validation_churn_f1": val_f1,
            }
        )
    depth_table = pd.DataFrame(depth_rows)
    print(depth_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # -----------------------------------------------------------------
    # 8. Cross-validation tuning on training rows only
    # -----------------------------------------------------------------

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )

    print("\nTuning Logistic Regression...")
    lr_grid = GridSearchCV(
        estimator=make_pipeline(LogisticRegression(max_iter=1000)),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_grid.fit(X_train, y_train)

    print("Best LR parameters:", lr_grid.best_params_)
    print(
        f"Best LR CV F1: {lr_grid.best_score_:.3f} "
        f"(std={lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f})"
    )

    print("\nTuning Random Forest (45 combinations, 225 fits)...")
    rf_grid = GridSearchCV(
        estimator=make_pipeline(
            RandomForestClassifier(random_state=42, n_jobs=-1)
        ),
        param_grid={
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train)

    print("Best RF parameters:", rf_grid.best_params_)
    print(
        f"Best RF CV F1: {rf_grid.best_score_:.3f} "
        f"(std={rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f})"
    )

    # -----------------------------------------------------------------
    # 9. Choose thresholds using validation costs only
    # -----------------------------------------------------------------

    print("\nValidation threshold and cost search:")

    candidate_models = {
        "Logistic Regression": lr_grid.best_estimator_,
        "Random Forest": rf_grid.best_estimator_,
    }

    threshold_results = {}
    for model_name, fitted_model in candidate_models.items():
        val_prob = fitted_model.predict_proba(X_val)[:, 1]
        best_threshold, threshold_table = choose_threshold(y_val, val_prob)
        threshold_results[model_name] = {
            "threshold": best_threshold,
            "table": threshold_table,
            "validation_cost": int(
                threshold_table.loc[
                    threshold_table["threshold"] == best_threshold,
                    "cost_inr",
                ].iloc[0]
            ),
        }
        print(
            f"{model_name}: threshold={best_threshold:.2f}, "
            f"validation_cost=INR {threshold_results[model_name]['validation_cost']:,}"
        )

    selected_name = min(
        threshold_results,
        key=lambda name: threshold_results[name]["validation_cost"],
    )
    selected_model = candidate_models[selected_name]
    selected_threshold = threshold_results[selected_name]["threshold"]

    print(f"\nSelected model (validation cost only): {selected_name}")
    print(f"Selected threshold: {selected_threshold:.2f}")

    # -----------------------------------------------------------------
    # 10. Final test evaluation exactly once
    # -----------------------------------------------------------------
    # Evaluate Logistic Regression on the held-out test set
    lr_test_model = lr_grid.best_estimator_
    lr_test_probabilities = lr_test_model.predict_proba(X_test)[:, 1]

    lr_threshold = threshold_results["Logistic Regression"]["threshold"]
    lr_test_predictions = (
        lr_test_probabilities >= lr_threshold
    ).astype(int)

    lr_test_metrics = metric_values(y_test, lr_test_predictions)
    lr_test_cost = cost_from_predictions(
        y_test, lr_test_predictions
    ) 

    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()
    test_metrics = metric_values(y_test, test_predictions)
    test_cost = int(1200 * fn + 300 * fp)
    no_action_cost = int(1200 * int(y_test.sum()))
    
    offer_everyone_cost = int(300 * (y_test == 0).sum())
    print("\nFinal held-out test results:")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(
        f"Precision={test_metrics['precision']:.3f}, "
        f"Recall={test_metrics['recall']:.3f}, "
        f"F1={test_metrics['f1']:.3f}, "
        f"Accuracy={test_metrics['accuracy']:.3f}"
    )
    print(f"Selected model cost: INR {test_cost:,}")
    print(f"No-action cost: INR {no_action_cost:,}")
    print(f"Offer-everyone cost: INR {offer_everyone_cost:,}")
    if no_action_cost > 0:
        print(
            f"Selected cost as percentage of no-action cost: "
            f"{100 * test_cost / no_action_cost:.1f}%"
        )

    # -----------------------------------------------------------------
    # 11. Explain the selected model
    # -----------------------------------------------------------------

    print("\nModel explanation:")

    fitted_preprocessor = selected_model.named_steps["preprocess"]
    fitted_estimator = selected_model.named_steps["model"]

    try:
        output_feature_names = fitted_preprocessor.get_feature_names_out()
        output_feature_names = [
            name.replace("num_", "").replace("cat_", "")
            for name in output_feature_names
        ]

        if hasattr(fitted_estimator, "feature_importances_"):
            importances = pd.DataFrame(
                {
                    "feature": output_feature_names,
                    "importance": fitted_estimator.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
            print("Top 5 Random Forest feature importances:")
            print(
                importances.head(5).to_string(
                    index=False, float_format=lambda x: f"{x:.3f}"
                )
            )
        elif hasattr(fitted_estimator, "coef_"):
            coefficients = pd.DataFrame(
                {
                    "feature": output_feature_names,
                    "coefficient": fitted_estimator.coef_[0],
                }
            )
            coefficients["absolute"] = coefficients["coefficient"].abs()
            coefficients = coefficients.sort_values(
                "absolute", ascending=False
            )
            print("Largest Logistic Regression coefficients:")
            print(
                coefficients[
                    ["feature", "coefficient"]
                ].head(12).to_string(
                    index=False, float_format=lambda x: f"{x:.3f}"
                )
            )
    except Exception as exc:
        print("Feature explanation could not be printed:", exc)
        print("\nLogistic Regression coefficient signs:")

    lr_model = lr_grid.best_estimator_
    lr_preprocessor = lr_model.named_steps["preprocess"]
    lr_estimator = lr_model.named_steps["model"]

    lr_feature_names = lr_preprocessor.get_feature_names_out()
    lr_coefficients = lr_estimator.coef_[0]

    for feature in [
        "support_calls_90d",
        "tenure_months",
        "n_failed_6m",
    ]:
        for name, coefficient in zip(
            lr_feature_names, lr_coefficients
        ):
            if name.endswith(feature):
                print(f"{feature}: {coefficient:.3f}")

    # -----------------------------------------------------------------
    # 12. Save model, test scores, and report
    # -----------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = OUTPUT_DIR / "churn_model.joblib"
    scores_path = OUTPUT_DIR / "test_scores.csv"
    report_path = OUTPUT_DIR / "part_b_report.txt"

    joblib.dump(selected_model, model_path)

    test_scores = pd.DataFrame(
        {
            "subscriber_id": model_data.loc[
                X_test.index, "subscriber_id"
            ].values,
            "churn_probability": test_probabilities,
            "churned": y_test.values,
        }
    )
    test_scores.to_csv(scores_path, index=False)

    # Reload and verify predictions are identical.
    reloaded_model = joblib.load(model_path)
    reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]
    reload_check = bool(
        np.allclose(test_probabilities, reloaded_probabilities)
    )

    report_lines = [
        "TATA PLAY PART B - CHURN MODELLING REPORT",
        "=========================================",
         "",
        "LOGISTIC REGRESSION TEST RESULTS",
        f"LR Test Precision: {lr_test_metrics['precision']:.4f}",
        f"LR Test Recall: {lr_test_metrics['recall']:.4f}",
        f"LR Test F1: {lr_test_metrics['f1']:.4f}",
        f"LR Test Cost INR: {lr_test_cost}",
        "",
        f"Rows used: {len(model_data)}",
        f"Churners: {int(y.sum())}",
        f"Churn rate: {y.mean():.4%}",
        f"Train rows: {len(X_train)}",
        f"Validation rows: {len(X_val)}",
        f"Test rows: {len(X_test)}",
        f"Selected model: {selected_name}",
        f"Selected validation threshold: {selected_threshold:.2f}",
        f"Test TN: {int(tn)}",
        f"Test FP: {int(fp)}",
        f"Test FN: {int(fn)}",
        f"Test TP: {int(tp)}",
        f"Test precision: {test_metrics['precision']:.4f}",
        f"Test recall: {test_metrics['recall']:.4f}",
        f"Test F1: {test_metrics['f1']:.4f}",
        f"Test cost INR: {test_cost}",
        f"No-action cost INR: {no_action_cost}",
        f"Offer-everyone cost INR: {offer_everyone_cost}",
        f"Reload predictions identical: {reload_check}",
        "",
        "Leakage columns excluded from final model:",
        "closure_request_logged, next_cycle_recharge_inr",
        "",
        "Test set was held out before preprocessing, tuning, and threshold selection.",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nSaved files:")
    print(model_path)
    print(scores_path)
    print(report_path)
    print(f"Reload prediction check: {reload_check}")
    print("\nPART B SCRIPT FINISHED")


if __name__ == "__main__":
    main()