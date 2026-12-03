import json
import os
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from llm_client import call_llm, reset_recovery_count


# 1. Define the Pydantic model
class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# 2. Demonstrate Pydantic validation
print("PYDANTIC VALIDATION DEMONSTRATION")

demo = TicketRecord(
    subscriber_id="TP00001",
    category="billing",
    urgency="3",
    wants_refund=True
)
print("String urgency converted to:", demo.urgency)
print("Converted type:", type(demo.urgency).__name__)

for test_data in [
    {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": 9,
        "wants_refund": False
    },
    {
        "subscriber_id": "TP00001",
        "category": "refund",
        "urgency": 3,
        "wants_refund": True
    }
]:
    try:
        TicketRecord(**test_data)
    except ValidationError as error:
        for item in error.errors():
            print(
                "Field:", item["loc"],
                "| Error type:", item["type"]
            )


# 3. Create the output parser and prompt
parser = PydanticOutputParser(pydantic_object=TicketRecord)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the required fields from the customer ticket.\n"
        "Return only valid JSON matching the required schema.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)


# 4. Convert LangChain messages and call the LLM
def run_extraction(prompt_value):
    """Convert prompt messages and call the configured LLM."""
    messages = []

    for msg in prompt_value.to_messages():
        role = msg.type

        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": str(msg.content)
        })

    return call_llm(messages)


# 5. Build the extraction chain
extraction_chain = prompt | run_extraction | parser


# 6. Extract one ticket with up to two retries
def extract_ticket(ticket_text):
    """Extract and validate one ticket, retrying failures twice."""
    messages = []

    prompt_value = prompt.invoke({"ticket": ticket_text})

    for msg in prompt_value.to_messages():
        role = msg.type
        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": str(msg.content)
        })

    raw_chain = prompt | run_extraction

    for attempt in range(1, 4):
        reply = None

        try:
            if attempt == 1:
                reply = raw_chain.invoke({"ticket": ticket_text})
            else:
                reply = call_llm(messages)

            record = parser.parse(reply)

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record.model_dump()
            }

        except Exception as error:
            if attempt == 3:
                break

            if reply is not None:
                messages.append({
                    "role": "assistant",
                    "content": reply
                })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None
    }


# 7. Read all 150 tickets in original order
tickets = pd.read_csv("data/raw/tickets.csv")
tickets["text"] = tickets["text"].fillna("").astype(str)

mock_llm.reset()
reset_recovery_count()

results = []

for row in tickets.itertuples(index=False):
    result = extract_ticket(row.text)

    results.append({
        "ticket_id": row.ticket_id,
        "status": result["status"],
        "attempts": result["attempts"],
        "record": result["record"]
    })


# 8. Save JSON Lines output
os.makedirs("outputs", exist_ok=True)

output_path = "outputs/ticket_extraction.jsonl"

with open(output_path, "w", encoding="utf-8") as file:
    for item in results:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")


# 9. Print evaluation summary
valid_results = [
    item for item in results if item["status"] == "valid"
]

manual_results = [
    item for item in results if item["status"] == "manual_review"
]

first_try = sum(item["attempts"] == 1 for item in valid_results)
one_retry = sum(item["attempts"] == 2 for item in valid_results)

refund_count = sum(
    item["record"]["wants_refund"]
    for item in valid_results
)

null_subscriber_count = sum(
    item["record"]["subscriber_id"] is None
    for item in valid_results
)

print("\nTICKET EXTRACTION RESULTS")
print("Total tickets:", len(results))
print("Valid first try:", first_try)
print("Valid after one retry:", one_retry)
print("Manual review:", len(manual_results))
print("Valid records:", len(valid_results))
print("Wants refund:", refund_count)
print("Null subscriber IDs:", null_subscriber_count)

print(
    "Recovered rate limits:",
    __import__("llm_client").RATE_LIMIT_RECOVERIES
)

print("\nSaved:", output_path)