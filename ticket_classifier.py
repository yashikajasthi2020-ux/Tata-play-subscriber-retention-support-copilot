import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from llm_client import call_llm, reset_recovery_count


# 1. Read ticket data
tickets = pd.read_csv("data/raw/tickets.csv")

# Remove unreadable tickets (the four rows containing only ...)
tickets["text"] = tickets["text"].fillna("").astype(str).str.strip()
tickets = tickets[~tickets["text"].str.fullmatch(r"\.{3,}")].copy()

print("Readable tickets:", len(tickets))


# 2. Read the 13 few-shot examples
examples = pd.read_csv("data/raw/few_shot_examples.csv")

few_shot_text = "\n\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}"
    for row in examples.head(13).itertuples(index=False)
)


# 3. Define the three system prompts
weak_system = "TICKET CLASSIFIER. Classify the ticket."

strong_system = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.
Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Return only the label. Do not explain your answer.
Do not create any new labels.
"""

few_shot_system = strong_system + "\n\nExamples:\n" + few_shot_text


# 4. Function that sends LangChain messages to the LLM
def run_llm(prompt_value):
    """Convert LangChain messages and call the LLM client."""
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


# 5. Create the three LangChain chains
weak_prompt = ChatPromptTemplate.from_messages([
    ("system", weak_system),
    ("human", "{ticket}")
])

strong_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system),
    ("human", "{ticket}")
])

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system),
    ("human", "{ticket}")
])

weak_chain = weak_prompt | run_llm | StrOutputParser()
zero_shot_chain = strong_prompt | run_llm | StrOutputParser()
few_shot_chain = few_shot_prompt | run_llm | StrOutputParser()


# 6. Run one experiment at a time
def run_experiment(chain, experiment_name):
    """Run a classifier on all tickets and report its results."""
    mock_llm.reset()
    reset_recovery_count()

    predictions = []

    for ticket in tickets["text"]:
        result = chain.invoke({"ticket": ticket})
        predictions.append(str(result).strip())

    valid_labels = {
        "billing", "signal", "plan_change", "cancellation"
    }

    valid_count = sum(p in valid_labels for p in predictions)
    correct_count = sum(
        p == actual
        for p, actual in zip(predictions, tickets["true_category"])
    )

    print(f"\n{experiment_name.upper()} RESULTS")
    print("Valid labels:", valid_count, "/", len(tickets))
    print("Correct predictions:", correct_count, "/", len(tickets))
    print("Accuracy:", round(correct_count / len(tickets) * 100, 2), "%")
    print("Recovered rate limits:", reset_recovery_count_value())

    return predictions


def reset_recovery_count_value():
    """Return the current rate-limit recovery count."""
    import llm_client
    return llm_client.RATE_LIMIT_RECOVERIES


# 7. Run weak, zero-shot and few-shot experiments
weak_predictions = run_experiment(weak_chain, "Weak prompt")
zero_predictions = run_experiment(zero_shot_chain, "Zero-shot")
few_predictions = run_experiment(few_shot_chain, "Few-shot")


# 8. Save classification results
results = pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "true_category": tickets["true_category"],
    "zero_shot": zero_predictions,
    "few_shot": few_predictions
})

results.to_csv("outputs/ticket_classification.csv", index=False)

print("\nSaved: outputs/ticket_classification.csv")


# 9. Show the four few-shot mistakes
wrong = results[results["few_shot"] != results["true_category"]]

print("\nFEW-SHOT MISCLASSIFIED TICKETS")
print(wrong.to_string(index=False))
print("\nTotal few-shot mistakes:", len(wrong))