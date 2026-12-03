import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm
from policy_assistant import retrieve


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"

CUTOFF_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"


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


# --------------------------------------------------
# PYDANTIC OUTPUT MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)


# --------------------------------------------------
# LOAD SUBSCRIBER FEATURES FROM SQLITE
# --------------------------------------------------

def load_subscriber_features(subscriber_id):

    query = """
    WITH recharge_summary AS (
        SELECT
            subscriber_id,
            SUM(
                CASE
                    WHEN LOWER(TRIM(status)) = 'success'
                    THEN 1 ELSE 0
                END
            ) AS n_success_6m,
            SUM(
                CASE
                    WHEN LOWER(TRIM(status)) = 'failed'
                    THEN 1 ELSE 0
                END
            ) AS n_failed_6m,
            MAX(
                CASE
                    WHEN LOWER(TRIM(status)) = 'success'
                    THEN recharge_date
                END
            ) AS last_success_date
        FROM recharges
        WHERE recharge_date >= ?
          AND recharge_date <= ?
        GROUP BY subscriber_id
    )
    SELECT
        s.subscriber_id,
        s.city,
        s.plan_id,
        s.tenure_months,
        s.age,
        s.payment_mode,
        s.auto_renew,
        s.add_on_count,
        s.monthly_recharge_inr,
        s.hours_watched_per_week,
        s.hd_hours_per_week,
        s.sports_hours_per_week,
        s.channels_watched,
        s.support_calls_90d,
        COALESCE(r.n_success_6m, 0) AS n_success_6m,
        COALESCE(r.n_failed_6m, 0) AS n_failed_6m,
        CASE
            WHEN r.last_success_date IS NULL THEN NULL
            ELSE julianday(?) - julianday(r.last_success_date)
        END AS recency_days
    FROM subscribers s
    LEFT JOIN recharge_summary r
        ON s.subscriber_id = r.subscriber_id
    WHERE s.subscriber_id = ?
    """

    with sqlite3.connect(DB_PATH) as connection:
        result = pd.read_sql_query(
            query,
            connection,
            params=(
                WINDOW_START,
                CUTOFF_DATE,
                CUTOFF_DATE,
                subscriber_id,
            ),
        )

    if result.empty:
        raise ValueError(
            f"Subscriber not found in database: {subscriber_id}"
        )

    result = result[FEATURES].replace({None: np.nan})

    return result


# --------------------------------------------------
# ASSIGN RISK BAND
# --------------------------------------------------

def get_risk_band(probability):

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    else:
        return "Low"


# --------------------------------------------------
# VALIDATE RETENTION OFFER RULES
# --------------------------------------------------

def get_expected_action(risk_band, failed_recharges, tenure):

    if risk_band != "High":
        return "No retention offer"

    elif failed_recharges >= 3:
        return "Auto-renew setup call + 7-day grace extension"

    elif tenure >= 12:
        return "15% loyalty discount next three recharges"

    else:
        return "Free add-on pack 2 months"


# --------------------------------------------------
# PARSE LLM JSON RESPONSE
# --------------------------------------------------
def parse_llm_response(response):
    if isinstance(response, dict):
        parsed = response
    else:
        response_text = str(response).strip()

        if response_text.startswith(""):
            lines = response_text.splitlines()
            lines = lines[1:]

            if lines and lines[-1].strip() == "":
                lines = lines[:-1]

            response_text = "\n".join(lines).strip()

        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError:
            start = response_text.find("{")
            end = response_text.rfind("}")

            if start == -1 or end == -1 or end < start:
                raise ValueError(
                    "LLM response does not contain valid JSON."
                )

            parsed = json.loads(response_text[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")

    return parsed


# --------------------------------------------------
# BUILD RETENTION BRIEF
# --------------------------------------------------

def build_brief(subscriber_id, model, priority, segments):

    subscriber_id = str(subscriber_id)

    # Load subscriber features from SQLite
    features = load_subscriber_features(subscriber_id)

    # Generate model probability
    model_probability = float(
        model.predict_proba(features)[:, 1][0]
    )

    if not np.isfinite(model_probability):
        raise ValueError("Model returned an invalid churn probability.")

    # Get the saved Part C probability
    saved_row = priority.loc[
        priority["subscriber_id"].astype(str) == subscriber_id
    ]

    if saved_row.empty:
        raise ValueError(
            f"Subscriber missing from priority file: {subscriber_id}"
        )

    saved_probability = float(
        saved_row.iloc[0]["churn_probability"]
    )

    if not np.isfinite(saved_probability) or not 0 <= saved_probability <= 1:
        raise ValueError("Invalid saved churn probability.")

    # Part C saved probability is used consistently for decisions
    probability = saved_probability

    risk_band = get_risk_band(probability)

    # Get subscriber segment
    segment_row = segments.loc[
        segments["subscriber_id"].astype(str) == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(
            f"Segment missing for subscriber: {subscriber_id}"
        )

    segment_name = str(
        segment_row.iloc[0]["segment_name"]
    )

    tenure = int(features.iloc[0]["tenure_months"])
    failed_recharges = int(features.iloc[0]["n_failed_6m"])

    # Retrieve relevant policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    policy_results = retrieve(query, k=3)

    if not policy_results:
        raise ValueError("No policy context retrieved.")

    policy_context = ""
    valid_sources = set()

    for item in policy_results:

        source = item["source"]
        valid_sources.add(source)

        policy_context += (
            f"[{source}]\n"
            f"{item['text']}\n\n"
        )

    if not valid_sources:
        raise ValueError("No valid policy source found.")

    # Facts supplied to the LLM
    facts = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed_recharges}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    system_message = (
        "RETENTION BRIEF\n"
        "Generate exactly one valid JSON object with these fields: "
        "subscriber_id, risk_band, recommended_action, policy_source. "
        "Copy subscriber_id and risk_band from the supplied facts. "
        "Use only the supplied facts and policy context. "
        "Do not invent policy rules. "
        "The policy_source must be an actual policy filename "
        "from the supplied context. "
        "Return JSON only, without markdown."
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": facts},
    ]

    
    # Validate response and retry up to three attempts
    last_error = None

    expected_action = get_expected_action(
        risk_band,
        failed_recharges,
        tenure,
    )

    for attempt in range(3):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        )

       
        try:
            parsed = json.loads(response)

            if not isinstance(parsed, dict):
                raise ValueError("LLM response must be a JSON object.")

            policy_source = str(
                parsed.get("policy_source", "")
            ).strip()

            if policy_source not in valid_sources:
                raise ValueError(
                    "Policy source is not in retrieved policy context."
                )

            llm_action = str(
                parsed.get("recommended_action", "")
            ).strip().lower()

            action_text = (
                llm_action
                .replace("-", " ")
                .replace("%", " percent")
            )

            if expected_action == "Auto-renew setup call + 7-day grace extension":
                action_valid = (
                    "auto renew" in action_text
                    and "grace extension" in action_text
                    and "7 day" in action_text
                )

            elif expected_action == "15% loyalty discount next three recharges":
                action_valid = (
                    "loyalty discount" in action_text
                    and "15 percent" in action_text
                    and "next three recharges" in action_text
                )

            elif expected_action == "Free add-on pack 2 months":
                action_valid = (
                    "free add on pack" in action_text
                    and "2 months" in action_text
                )

            else:
                action_valid = (
                    "no retention offer" in action_text
                )

            if not action_valid:
                raise ValueError(
                    "LLM recommendation does not match retention rules."
                )

            parsed["subscriber_id"] = subscriber_id
            parsed["risk_band"] = risk_band
            parsed["recommended_action"] = expected_action

            brief = RetentionBrief.model_validate(parsed)

            return brief

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            last_error = str(error)

            if attempt == 2:
                break

            messages.append({
                "role": "assistant",
                "content": str(response),
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR:\n"
                    f"{last_error}\n"
                    "Return one corrected JSON object only. "
                    "Use the supplied policy context and a valid policy filename."
                ),
            })

    raise ValueError(
        f"Manual review required for {subscriber_id}: {last_error}"
    )

# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nRETENTION COPILOT")

    model = joblib.load(MODEL_PATH)

    priority = pd.read_csv(
        PRIORITY_PATH,
        dtype={"subscriber_id": str},
    )

    segments = pd.read_csv(
        SEGMENTS_PATH,
        dtype={"subscriber_id": str},
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    valid_briefs = []
    manual_review = []

    for subscriber_id in priority["subscriber_id"].astype(str):

        try:
            brief = build_brief(
                subscriber_id,
                model,
                priority,
                segments,
            )

            valid_briefs.append(brief)

            print(
                subscriber_id,
                "|",
                brief.risk_band,
                "|",
                brief.recommended_action,
            )

        except Exception as error:

            manual_review.append(subscriber_id)

            print(
                "MANUAL REVIEW:",
                subscriber_id,
                "|",
                error,
            )

    # Save valid briefs as JSONL
    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        for brief in valid_briefs:
            file.write(
                brief.model_dump_json() + "\n"
            )

    print("\nRETENTION COPILOT RESULTS")
    print("Total priority subscribers:", len(priority))
    print("Valid briefs:", len(valid_briefs))
    print("Manual review:", len(manual_review))

    print("\nRISK BAND COUNTS")

    for band in ["High", "Medium", "Low"]:

        count = sum(
            brief.risk_band == band
            for brief in valid_briefs
        )

        print(band, ":", count)

    print("\nRECOMMENDED ACTION COUNTS")

    action_counts = {}

    for brief in valid_briefs:

        action = brief.recommended_action

        action_counts[action] = (
            action_counts.get(action, 0) + 1
        )

    for action, count in action_counts.items():
        print(action, ":", count)

    print("\nSaved:", OUTPUT_PATH)


if __name__== "__main__":
    main()