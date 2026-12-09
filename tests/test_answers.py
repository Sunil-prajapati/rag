"""The answer step and the LLM call, without a database or a model."""

import io
import json

import pytest

from app import ask, llm

HITS = [
    {"file": "a.pdf", "page": 3, "content": "first passage", "score": 1},
    {"file": "b.md", "page": None, "content": "second passage", "score": 1},
]


def answer(monkeypatch, reply, hits=HITS):
    monkeypatch.setattr(ask, "retrieve", lambda question: hits)
    monkeypatch.setattr(ask, "chat", lambda messages: reply)
    return ask.answer_question("a question")


def test_citations_become_sources(monkeypatch):
    result = answer(monkeypatch, "Yes [2].")
    assert [(s["number"], s["file"]) for s in result["sources"]] == [(2, "b.md")]
    assert result["warnings"] == []


def test_a_source_that_does_not_exist_is_reported(monkeypatch):
    result = answer(monkeypatch, "Yes [1][7].")
    assert [s["number"] for s in result["sources"]] == [1]
    assert "[7]" in result["warnings"][0]


def test_an_answer_without_citation_is_flagged(monkeypatch):
    assert answer(monkeypatch, "Just trust me.")["warnings"]
    assert answer(monkeypatch, ask.NO_ANSWER)["warnings"] == []


def test_passages_are_listed_even_without_a_citation(monkeypatch):
    result = answer(monkeypatch, "Just trust me.")
    assert result["sources"] == []
    assert [(p["number"], p["file"], p["page"]) for p in result["passages"]] == [
        (1, "a.pdf", 3),
        (2, "b.md", None),
    ]


def test_no_passages_is_an_error(monkeypatch):
    with pytest.raises(ask.NoPassages):
        answer(monkeypatch, "unused", hits=[])


def test_citation_formats():
    assert ask.cited_numbers("a [1, 3] b 【2】 c [1]") == [1, 2, 3]


def test_passages_are_numbered_in_the_prompt():
    prompt = ask.build_messages("why?", HITS)[1]["content"]
    assert "[1] (a.pdf, page 3)" in prompt and "[2] (b.md)" in prompt


def test_unreachable_model_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "LLM_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(llm.LLMError, match="Could not reach Ollama"):
        llm.chat([])


def test_a_garbled_reply_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(
        llm.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>oops")
    )
    with pytest.raises(llm.LLMError, match="not valid JSON"):
        llm.chat([])


def test_the_cloud_needs_a_key(monkeypatch):
    monkeypatch.setattr(llm, "LLM_BASE_URL", llm.CLOUD_URL)
    monkeypatch.setattr(llm, "OLLAMA_API_KEY", "")
    with pytest.raises(llm.LLMError, match="OLLAMA_API_KEY"):
        llm.chat([])


# Gemini. No test calls Google: the web request is replaced by a stand-in.
FAKE_KEY = "not-a-real-key"
CONVERSATION = [
    {"role": "system", "content": "Answer only from the sources."},
    {"role": "user", "content": "Sources: [1] text. Question: why?"},
]


def gemini(monkeypatch, reply=None, model="test-model", key=FAKE_KEY):
    """Use Gemini with a made-up key. Returns the requests that were sent."""
    monkeypatch.setattr(llm, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(llm, "GEMINI_API_KEY", key)
    monkeypatch.setattr(llm, "GEMINI_MODEL", model)
    sent = []

    def fake_urlopen(request, timeout=None):
        sent.append(request)
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    return sent


def reply_with(*parts, finish="STOP"):
    return {"candidates": [{"content": {"parts": list(parts)}, "finishReason": finish}]}


def test_gemini_gets_the_key_in_a_header_never_in_the_address(monkeypatch):
    sent = gemini(monkeypatch, reply_with({"text": "ok"}))
    assert llm.chat(CONVERSATION) == "ok"
    request = sent[0]
    assert request.full_url.endswith("/models/test-model:generateContent")
    assert FAKE_KEY not in request.full_url
    assert request.get_header("X-goog-api-key") == FAKE_KEY


def test_gemini_request_has_the_system_prompt_and_the_question(monkeypatch):
    sent = gemini(monkeypatch, reply_with({"text": "ok"}))
    llm.chat(CONVERSATION)
    body = json.loads(sent[0].data)
    assert body["systemInstruction"]["parts"][0]["text"] == CONVERSATION[0]["content"]
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": CONVERSATION[1]["content"]}]}
    ]
    assert "generationConfig" not in body  # the model's own default is used


def test_gemini_thinking_text_is_not_part_of_the_answer(monkeypatch):
    gemini(
        monkeypatch,
        reply_with({"text": "private notes", "thought": True}, {"text": "The "}, {"text": "answer"}),
    )
    assert llm.chat(CONVERSATION) == "The answer"


def test_gemini_refusing_the_question_gives_a_clear_error(monkeypatch):
    gemini(monkeypatch, {"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(llm.LLMError, match="refused.*SAFETY"):
        llm.chat(CONVERSATION)


@pytest.mark.parametrize(
    "reply, reason",
    [({"candidates": []}, "no answer"), (reply_with(finish="SAFETY"), "SAFETY")],
)
def test_gemini_empty_answers_give_a_clear_error(monkeypatch, reply, reason):
    gemini(monkeypatch, reply)
    with pytest.raises(llm.LLMError, match=f"empty answer.*{reason}"):
        llm.chat(CONVERSATION)


def test_gemini_needs_a_key(monkeypatch):
    gemini(monkeypatch, reply_with({"text": "ok"}), key="")
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm.chat(CONVERSATION)


@pytest.mark.parametrize("model", ["", "../other", "a b", "model?key=1"])
def test_gemini_model_name_must_be_plain(monkeypatch, model):
    sent = gemini(monkeypatch, reply_with({"text": "ok"}), model=model)
    with pytest.raises(llm.LLMError, match="GEMINI_MODEL"):
        llm.chat(CONVERSATION)
    assert not sent  # nothing was sent anywhere


def test_gemini_rejecting_the_key_gives_a_clear_error(monkeypatch):
    gemini(monkeypatch)

    def reject(request, timeout=None):
        raise llm.urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"error": "bad key"}')
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", reject)
    with pytest.raises(llm.LLMError, match="Gemini returned error 403"):
        llm.chat(CONVERSATION)


def busy_then_ok(failures):
    """A urlopen stand-in that says "too busy" a few times, then answers."""
    calls = []

    def fake(request, timeout=None):
        calls.append(request)
        if len(calls) <= failures:
            raise llm.urllib.error.HTTPError(
                request.full_url, 503, "Unavailable", {}, io.BytesIO(b'{"error": "busy"}')
            )
        return io.BytesIO(json.dumps(reply_with({"text": "ok"})).encode())

    return fake, calls


def test_gemini_is_asked_again_when_it_is_too_busy(monkeypatch):
    gemini(monkeypatch)
    fake, calls = busy_then_ok(failures=2)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    assert llm.chat(CONVERSATION) == "ok" and len(calls) == 3


def test_gemini_gives_up_after_three_busy_replies(monkeypatch):
    gemini(monkeypatch)
    fake, calls = busy_then_ok(failures=5)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    with pytest.raises(llm.LLMError, match="error 503"):
        llm.chat(CONVERSATION)
    assert len(calls) == 3


def test_a_wrong_key_is_not_tried_again(monkeypatch):
    gemini(monkeypatch)
    calls = []

    def reject(request, timeout=None):
        calls.append(request)
        raise llm.urllib.error.HTTPError(request.full_url, 403, "No", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", reject)
    with pytest.raises(llm.LLMError, match="error 403"):
        llm.chat(CONVERSATION)
    assert len(calls) == 1


def test_only_known_providers_are_accepted():
    llm.check_provider("ollama")
    llm.check_provider("gemini")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        llm.check_provider("gemni")


def test_the_app_says_where_the_text_goes(monkeypatch):
    assert "this computer" in llm.describe()
    monkeypatch.setattr(llm, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(llm, "GEMINI_MODEL", "test-model")
    assert "Google" in llm.describe() and "test-model" in llm.describe()
