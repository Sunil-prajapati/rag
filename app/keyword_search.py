"""Keyword search: find the passages that share words with a question.

python -m app.keyword_search "What values of b and k1 were used for BM25?"

It uses PostgreSQL full-text search. Words are compared after stemming, so
"trained" matches "training", but "car" never matches "vehicle".
"""

import sys

from app.db import connect
from app.search import TOP_K, print_hits

# ts_rank scores a chunk higher the more often it contains the words. It scored
# better on the dev questions than ts_rank_cd, which rewards words that are
# close together. Unlike BM25, it does not count rare words as more important.
RANKING = "ts_rank(c.search_text, q.query)"


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    with connect() as conn:
        # plainto_tsquery cleans and stems the question, but joins the words
        # with & (all must be present). A whole question rarely matches that
        # way, so join them with | (any word) and let the ranking sort them.
        rows = conn.execute(
            "WITH q AS (SELECT replace("
            "plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS query)"
            f" SELECT c.id, d.file_name, c.page, c.content, {RANKING} AS score"
            " FROM chunks c JOIN documents d ON d.id = c.document_id, q"
            " WHERE c.search_text @@ q.query"  # @@ means "matches"
            " ORDER BY score DESC, c.id LIMIT %s",
            (question, top_k),
        ).fetchall()
    return [
        {"id": chunk_id, "file": name, "page": page, "content": content, "score": score}
        for chunk_id, name, page, content, score in rows
    ]


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python -m app.keyword_search "your question"')
        return
    sys.stdout.reconfigure(errors="replace")
    hits = search(question)
    if not hits:
        print("No chunk contains any of these words.")
    print_hits(hits)


if __name__ == "__main__":
    main()
