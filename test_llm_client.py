import mock_llm
import llm_client
from llm_client import call_llm


messages = [
    {"role": "user", "content": "Hello"}
]

print("TEST 1: 401 ERROR")
mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    json={
        "model": "openai/gpt-4o-mini",
        "messages": messages
    }
)
print("Status code:", response.status_code)


print("\nTEST 2: 404 ERROR")
mock_llm.reset()

response = mock_llm.post(
    "https://wrong-url.com",
    headers={"Authorization": "Bearer test"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": messages
    }
)
print("Status code:", response.status_code)


print("\nTEST 3: MAX TOKENS")
mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={"Authorization": "Bearer test"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "max_tokens": 3
    }
)
print("Finish reason:", response.json()["choices"][0]["finish_reason"])


print("\nTEST 4: MEMORY")
mock_llm.reset()

first = call_llm([
    {"role": "user", "content": "What is my name?"}
])
print("Without memory:", first)

second = call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
])
print("With memory:", second)


print("\nTEST 5: RATE LIMIT RECOVERY")
mock_llm.reset()
llm_client.reset_recovery_count()

original_post = mock_llm.post
post_count = 0


def counted_post(*args, **kwargs):
    global post_count
    post_count += 1
    return original_post(*args, **kwargs)


mock_llm.post = counted_post

try:
    for i in range(30):
        call_llm(messages)

finally:
    mock_llm.post = original_post

print("Total requests:", post_count)
print("Recovered rate limits:", llm_client.RATE_LIMIT_RECOVERIES)