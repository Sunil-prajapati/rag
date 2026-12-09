"""Sends a conversation to a language model and returns the reply.

Only this file knows how the model is called. LLM_PROVIDER chooses:
  ollama  a model on this computer (or Ollama's cloud), the default
  gemini  Google's Gemini API. Questions and passages are sent to Google.
"""

import http.client
import json
import re
import time
import urllib.error
import urllib.request

from app.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
    OLLAMA_API_KEY,
)

PROVIDERS = ("ollama", "gemini")
CLOUD_URL = "https://ollama.com"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"

# How many tokens the model can see at once (prompt + answer). Ollama silently
# drops text that does not fit, so raise this if you send longer or more chunks.
CONTEXT_TOKENS = 4096


# Layers to run on the graphics card. 0 = CPU only, because a very old card
# (such as a GT 710) can be slower than the CPU. Used for local models only.
GPU_LAYERS = 0


class LLMError(Exception):
    """A problem with the LLM call, with a message meant for the user."""


def check_provider(name: str) -> None:
    if name not in PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER is {name!r}. Use one of: {', '.join(PROVIDERS)}"
        )


# Fail when the program starts, not when the first question arrives
check_provider(LLM_PROVIDER)


def describe() -> str:
    """Which model answers, and where the text goes. Shown in the app."""
    if LLM_PROVIDER == "gemini":
        return f"Gemini {GEMINI_MODEL or '(no model set)'} on Google's servers"
    if LLM_BASE_URL == CLOUD_URL:
        return f"{LLM_MODEL} on Ollama's servers"
    return f"{LLM_MODEL} on this computer"


def post_json(request: urllib.request.Request, service: str, retries: int = 0) -> dict:
    """Send the request and return the JSON reply, or raise an LLMError.

    Error 503 ("too busy") is usually over within seconds, so it is tried again
    up to `retries` times.
    """
    for attempt in range(retries + 1):
        try:
            return read_reply(request, service)
        except urllib.error.HTTPError as error:
            if error.code == 503 and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            # 401/403 = key rejected, 402 = no credits, 404 = model not found,
            # 429 = quota used up
            detail = error.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"{service} returned error {error.code}: {detail}") from None


def read_reply(request: urllib.request.Request, service: str) -> dict:
    try:
        # A model on the CPU can need several minutes
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.load(response)
    except urllib.error.HTTPError:
        raise  # an answer from the service; post_json decides what to do with it
    # OSError covers refused and dropped connections and time-outs
    except (OSError, http.client.HTTPException) as error:
        raise LLMError(f"Could not reach {service} ({error}). Is it running?") from None
    except ValueError:
        raise LLMError(f"{service} sent a reply that is not valid JSON") from None
    if not isinstance(data, dict):
        raise LLMError(f"{service} sent a reply in an unexpected shape")
    return data


def chat_ollama(messages: list[dict]) -> str:
    headers = {"Content-Type": "application/json", "User-Agent": "rag-project"}
    if LLM_BASE_URL == CLOUD_URL:
        if not OLLAMA_API_KEY:
            raise LLMError("OLLAMA_API_KEY is empty. Add your key to the .env file.")
        # The key is only ever sent to Ollama's cloud
        headers["Authorization"] = f"Bearer {OLLAMA_API_KEY}"

    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": False,  # wait for the whole answer
        "options": {
            "temperature": 0,  # less random, better for facts
            "num_ctx": CONTEXT_TOKENS,
        },
    }
    if LLM_BASE_URL != CLOUD_URL:
        body["options"]["num_gpu"] = GPU_LAYERS

    request = urllib.request.Request(
        f"{LLM_BASE_URL}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    data = post_json(request, f"Ollama at {LLM_BASE_URL}")
    answer = data.get("message", {}).get("content", "").strip()
    if not answer:
        raise LLMError("The model returned an empty answer")
    return answer


def chat_gemini(messages: list[dict]) -> str:
    if not GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY is empty. Add your key to the .env file.")
    # The name goes into the web address, so allow only plain model names
    if not re.fullmatch(r"[A-Za-z0-9._-]+", GEMINI_MODEL):
        raise LLMError(
            "GEMINI_MODEL is not set or not a plain model name. Pick one from"
            " https://ai.google.dev/gemini-api/docs/models and set it in .env."
        )

    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    body = {
        "contents": [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ],
        # No temperature is sent: newer Gemini models are tuned for their default
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}

    request = urllib.request.Request(
        f"{GEMINI_URL}/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "rag-project",
            # In a header, so the key never appears in a web address or a log
            "x-goog-api-key": GEMINI_API_KEY,
        },
    )
    data = post_json(request, "Gemini", retries=2)

    blocked = (data.get("promptFeedback") or {}).get("blockReason")
    if blocked:
        raise LLMError(f"Gemini refused this question and passages ({blocked})")
    candidates = data.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    parts = (candidate.get("content") or {}).get("parts") or []
    # Some models also return their "thinking"; it is not part of the answer
    answer = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not answer:
        reason = candidate.get("finishReason", "no answer")
        raise LLMError(f"Gemini returned an empty answer ({reason})")
    return answer


def chat(messages: list[dict]) -> str:
    if LLM_PROVIDER == "gemini":
        return chat_gemini(messages)
    return chat_ollama(messages)
