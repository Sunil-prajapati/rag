"""Sends a conversation to a model served by Ollama and returns the reply.

Only this file knows how the LLM is called.
"""

import http.client
import json
import urllib.error
import urllib.request

from app.config import LLM_BASE_URL, LLM_MODEL, OLLAMA_API_KEY

CLOUD_URL = "https://ollama.com"

# How many tokens the model can see at once (prompt + answer). Ollama silently
# drops text that does not fit, so raise this if you send longer or more chunks.
CONTEXT_TOKENS = 4096


# Layers to run on the graphics card. 0 = CPU only, because a very old card
# (such as a GT 710) can be slower than the CPU. Used for local models only.
GPU_LAYERS = 0


class LLMError(Exception):
    """A problem with the LLM call, with a message meant for the user."""


def chat(messages: list[dict]) -> str:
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
    try:
        # A model on the CPU can need several minutes
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        # 401 = key rejected, 402 = no credits, 404 = model not found
        detail = error.read().decode("utf-8", "replace")[:300]
        raise LLMError(f"Ollama returned error {error.code}: {detail}") from None
    # OSError covers refused and dropped connections and time-outs
    except (OSError, http.client.HTTPException) as error:
        raise LLMError(
            f"Could not reach Ollama at {LLM_BASE_URL} ({error}). Is it running?"
        ) from None
    except ValueError:
        raise LLMError("Ollama sent a reply that is not valid JSON") from None

    answer = data.get("message", {}).get("content", "").strip()
    if not answer:
        raise LLMError("The model returned an empty answer")
    return answer
