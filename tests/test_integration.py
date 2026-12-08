"""The searches against the real database. Read-only.

Skipped when the database is not running or holds no chunks.
"""

import psycopg
import pytest

from app.db import connect
from app.retriever import STORES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database():
    try:
        with connect() as conn:
            chunks = conn.execute("SELECT count(embedding) FROM chunks").fetchone()[0]
    except (psycopg.Error, OSError):
        pytest.skip("the database is not running")
    if not chunks:
        pytest.skip("no chunks in the database")


@pytest.mark.parametrize("method", ["vector", "keyword", "hybrid"])
def test_search_returns_passages_with_a_source(database, method):
    hits = STORES["pgvector"][method]("What is retrieval?", 3)
    assert 0 < len(hits) <= 3
    assert all({"id", "file", "page", "content", "score"} <= set(h) for h in hits)
    assert [h["score"] for h in hits] == sorted(
        (h["score"] for h in hits), reverse=True
    )


@pytest.mark.parametrize("text", ["a & b | !(c) <->", "O'Reilly \\ :*", "the", ""])
def test_keyword_search_accepts_any_text(database, text):
    STORES["pgvector"]["keyword"](text, 3)  # must not raise a syntax error
