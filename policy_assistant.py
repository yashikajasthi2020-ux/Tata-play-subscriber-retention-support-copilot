import os
import re
import csv
import json
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm


# POLICY DOCUMENTS
POLICY_DIR = "data/policies"

policy_files = sorted(
    f for f in os.listdir(POLICY_DIR)
    if f.endswith(".txt")
)

print("Policy files:", policy_files)


# TEXT CHUNKING
def chunk_text(text, size=400, overlap=60):
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


print("\nCHUNKING RESULTS")

for filename in policy_files:
    with open(
        os.path.join(POLICY_DIR, filename),
        "r",
        encoding="utf-8"
    ) as file:
        content = file.read()

    chunks = chunk_text(content)
    print(filename, len(chunks))

    # EMBEDDING AND CHROMADB STORAGE

embedding_function = (
    embedding_functions.ONNXMiniLM_L6_V2()
)

client = chromadb.Client()

collection = client.create_collection(
    name="tataplay_policies",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

documents = []
ids = []
metadatas = []

for filename in policy_files:
    with open(
        os.path.join(POLICY_DIR, filename),
        "r",
        encoding="utf-8"
    ) as file:
        content = file.read()

    chunks = chunk_text(content)

    for chunk_number, chunk in enumerate(chunks):
        documents.append(chunk)
        ids.append(f"{filename}_{chunk_number}")
        metadatas.append({
            "source": filename,
            "chunk": chunk_number
        })

collection.add(
    documents=documents,
    ids=ids,
    metadatas=metadatas
)

print("\nCHROMADB STORAGE RESULTS")
print("Total chunks stored:", collection.count())
print("Distance metric: cosine")
print("Embedding model: all-MiniLM-L6-v2")

# RETRIEVAL FUNCTION

def retrieve(query, k=3):

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["ids"][0])):

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": round(
                1 - results["distances"][0][i], 3
            ),
            "text": results["documents"][0][i]
        })

    return retrieved

    # RETRIEVAL TEST

print("\nRETRIEVAL TEST")

test_results = retrieve(
    "How can a subscriber cancel their connection?",
    k=3
)

for result in test_results:
    print("\nSource:", result["source"])
    print("Similarity:", result["similarity"])
    print("Text:", result["text"])

    # RETRIEVAL EVALUATION

with open("data/raw/policy_eval.csv", "r", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

print("\nRETRIEVAL EVALUATION")
print("Total questions:", len(questions))

top3_hits = 0
top1_hits = 0
answerable_similarities = []
unanswerable_similarities = []

for row in questions:
    question = row["question"]
    expected = row["expected_file"]

    results = retrieve(question, k=3)

    top1 = results[0]["source"]
    similarity = results[0]["similarity"]

    hit = expected in [r["source"] for r in results]

    if expected:
        if hit:
            top3_hits += 1
        if top1 == expected:
            top1_hits += 1
        answerable_similarities.append(similarity)
    else:
        unanswerable_similarities.append(similarity)

print("Top-3 file hits:", top3_hits)
print("Top-1 file hits:", top1_hits)

print("Answerable top-1 similarity range:",
      min(answerable_similarities),
      max(answerable_similarities))

print("Unanswerable top-1 similarities:",
      unanswerable_similarities)

# SAVE RETRIEVAL EVALUATION RESULTS
import pandas as pd

rag_results = []

for row in questions:
    expected = row["expected_file"].strip()
    result = collection.query(
        query_texts=[row["question"]],
        n_results=3
    )

    retrieved_files = result["metadatas"][0]
    top1 = retrieved_files[0]["source"]
    top3 = [item["source"] for item in retrieved_files]

    rag_results.append({
        "question": row["question"],
        "expected_file": expected,
        "top1_file": top1,
        "top3_files": ", ".join(top3),
        "top3_hit": expected in top3 if expected else False,
        "top1_hit": top1 == expected if expected else False
    })

pd.DataFrame(rag_results).to_csv(
    os.path.join("outputs", "rag_eval.csv"),
    index=False
)

print("Saved outputs/rag_eval.csv")

# KEYWORD BASELINE EVALUATION

def keyword_baseline(question):
    words = set(re.findall(r"[a-z]+", question.lower()))
    words -= set(mock_llm.STOP)

    scores = {}

    for filename in policy_files:
        with open(os.path.join(POLICY_DIR, filename), "r", encoding="utf-8") as f:
            text = f.read().lower()

        policy_words = set(re.findall(r"[a-z]+", text))
        policy_words -= set(mock_llm.STOP)

        scores[filename] = len(words & policy_words)

    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[0][0]


correct = 0
answerable_count = 0

for row in questions:
    expected = row["expected_file"].strip()

    if expected:
        answerable_count += 1
        predicted = keyword_baseline(row["question"])

        if predicted == expected:
            correct += 1

print("\nKEYWORD BASELINE RESULTS")
print("Answerable questions:", answerable_count)
print("Top-1 correct:", correct)
print("Top-1 accuracy:", round(correct / answerable_count, 3))

# SIMILARITY THRESHOLD AND GROUNDED ANSWER

THRESHOLD = 0.32

def answer(question):
    results = retrieve(question, k=3)

    if results[0]["similarity"] < THRESHOLD:
        return "I don't have enough information to answer that."

    context = ""

    for item in results:
        context += (
            f"[{item['source']}]\n"
            f"{item['text']}\n\n"
        )

    system_message = (
        "POLICY ASSISTANT\n"
        "Answer only using the provided policy context. "
        "If the context does not contain the answer, "
        "say you don't have enough information."
    )

    user_message = (
        f"CONTEXT:\n{context}"
        f"QUESTION:\n{question}"
    )

    return call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ])


print("\nGROUNDED ANSWER TEST")
print(answer("How can a subscriber cancel their connection?"))
print(answer("Does Tata Play provide free international flights?"))

def ungrounded_answer(question):
    system_message = (
        "POLICY ASSISTANT\n"
        "Answer the question using general knowledge. "
        "No policy documents or retrieved context are provided."
    )

    return call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": question}
    ])


print("\nUNGROUNDED ANSWER TEST")
print(
    ungrounded_answer(
        "How can a subscriber cancel their connection?"
    )
)
# SMALL CHUNK SIZE COMPARISON
print("\nSMALL CHUNK SIZE COMPARISON")

small_documents = []
small_ids = []
small_metadatas = []

for filename in policy_files:
    with open(
        os.path.join(POLICY_DIR, filename),
        "r",
        encoding="utf-8"
    ) as file:
        content = file.read()

    small_chunks = chunk_text(content, size=200, overlap=30)

    for chunk_number, chunk in enumerate(small_chunks):
        small_documents.append(chunk)
        small_ids.append(f"{filename}small{chunk_number}")
        small_metadatas.append({
            "source": filename,
            "chunk": chunk_number
        })

small_collection = client.create_collection(
    name="tataplay_policies_small_chunks",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

small_collection.add(
    documents=small_documents,
    ids=small_ids,
    metadatas=small_metadatas
)

small_top3_hits = 0
small_answerable_count = 0

for row in questions:
    expected = row["expected_file"].strip()

    if expected:
        small_answerable_count += 1

        result = small_collection.query(
            query_texts=[row["question"]],
            n_results=3
        )

        retrieved_files = [
            metadata["source"]
            for metadata in result["metadatas"][0]
        ]

        if expected in retrieved_files:
            small_top3_hits += 1

print("Chunk size: 200")
print("Overlap: 30")
print("Total chunks:", small_collection.count())
print("Answerable questions:", small_answerable_count)
print("Top-3 file hits:", small_top3_hits)