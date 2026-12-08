"""The HTTP layer: input checks and error messages.

The client is not used as a context manager, so no model is loaded at startup.
"""

import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import api
from app.ask import NoPassages
from app.llm import LLMError

client = TestClient(api.app)


@pytest.mark.parametrize(
    "name", ["notes.exe", "..", "CON.pdf", "", ".env", "a" * 200 + ".pdf"]
)
def test_unsafe_file_names_are_refused(name):
    with pytest.raises(HTTPException):
        api.safe_file_name(name)


def test_folders_are_removed_from_file_names():
    assert api.safe_file_name("..\\..\\windows\\paper.pdf") == "paper.pdf"
    assert api.safe_file_name("../../etc/notes.md") == "notes.md"


def test_the_web_page_and_its_files_are_served():
    page = client.get("/")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for name in ("app.js", "style.css"):
        assert f"/static/{name}" in page.text
        assert client.get(f"/static/{name}").status_code == 200


def test_the_page_never_inserts_text_as_html():
    # Documents and model replies are untrusted
    script = (api.STATIC / "app.js").read_text(encoding="utf-8")
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "eval("):
        assert risky not in script


@pytest.mark.parametrize("question", ["", "  ", "     ", "hi", "x" * 1001])
def test_bad_questions_are_refused(question):
    assert client.post("/ask", json={"question": question}).status_code == 422


@pytest.mark.parametrize(
    "error, status",
    [
        (NoPassages("empty"), 409),
        (LLMError("model down"), 502),
        (psycopg.OperationalError("refused"), 503),
    ],
)
def test_errors_become_http_statuses(monkeypatch, error, status):
    def fail(question):
        raise error

    monkeypatch.setattr(api, "answer_question", fail)
    response = client.post("/ask", json={"question": "why?"})
    assert response.status_code == status
    assert "detail" in response.json()


def test_a_good_question_is_passed_on_without_extra_spaces(monkeypatch):
    monkeypatch.setattr(api, "answer_question", lambda q: {"answer": q})
    response = client.post("/ask", json={"question": "  why?  "})
    assert response.json() == {"answer": "why?"}


def test_upload_refuses_other_file_types():
    response = client.post("/upload", files={"file": ("a.txt", b"hello")})
    assert response.status_code == 400


def test_upload_refuses_a_damaged_pdf():
    response = client.post("/upload", files={"file": ("broken.pdf", b"not a pdf")})
    assert response.status_code == 400
    assert not (api.DATA / "broken.pdf").exists()


def test_upload_refuses_large_files(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    response = client.post("/upload", files={"file": ("big.md", b"x" * 11)})
    assert response.status_code == 413
