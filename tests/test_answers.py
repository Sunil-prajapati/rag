"""The answer step and the LLM call, without a database or a model."""

import io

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
