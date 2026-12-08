"""The searches against the real database. Read-only.

Skipped when the database is not running or holds no chunks. They work with
whatever documents are stored.
"""

import re

import psycopg
import pytest

from app.db import connect
from app.retriever import STORES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database():
    """Returns a question made of words that really are in a stored chunk."""
    try:
        with connect() as conn:
            row = conn.execute(
                "SELECT content FROM chunks WHERE embedding IS NOT NULL"
                " ORDER BY length(content) DESC, id LIMIT 1"
            ).fetchone()
    except (psycopg.Error, OSError):
        pytest.skip("the database is not running")
    if not row:
        pytest.skip("no chunks in the database")
    return " ".join(re.findall(r"[A-Za-z]{5,}", row[0])[:8])


@pytest.mark.parametrize("method", ["vector", "keyword", "hybrid"])
def test_search_returns_passages_with_a_source(database, method):
    hits = STORES["pgvector"][method](database, 3)
    assert 0 < len(hits) <= 3
    assert all({"id", "file", "page", "content", "score"} <= set(h) for h in hits)
    assert [h["score"] for h in hits] == sorted(
        (h["score"] for h in hits), reverse=True
    )


@pytest.mark.parametrize("text", ["a & b | !(c) <->", "O'Reilly \\ :*", "the", ""])
def test_keyword_search_accepts_any_text(database, text):
    STORES["pgvector"]["keyword"](text, 3)  # must not raise a syntax error
