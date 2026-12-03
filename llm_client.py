import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
RATE_LIMIT_RECOVERIES = 0
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a request to the mock or live LLM API with retries."""
    global RATE_LIMIT_RECOVERIES

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is missing.")
        url = "https://openrouter.ai/api/v1/chat/completions"
    else:
        api_key = "mock-token"
        url = mock_llm.URL

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for n in range(4):
        if mode == "live":
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )
        else:
            response = mock_llm.post(
                url,
                headers=headers,
                json=payload
            )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Warning: Response was truncated because of max_tokens.")

            if n > 0:
                RATE_LIMIT_RECOVERIES += 1

            return choice["message"]["content"]

        if response.status_code == 429:
            if n == 3:
                raise RuntimeError("LLM API rate limit exceeded after 3 retries.")

            time.sleep(BASE_DELAY * (2 ** n))
            continue

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM API error {response.status_code}: {response.json()}"
            )

        raise RuntimeError(
            f"Unexpected LLM API error {response.status_code}: {response.json()}"
        )

    raise RuntimeError("LLM request failed.")


def reset_recovery_count():
    """Reset the recovered rate-limit counter."""
    global RATE_LIMIT_RECOVERIES
    RATE_LIMIT_RECOVERIES = 0