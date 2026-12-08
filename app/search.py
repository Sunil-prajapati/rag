"""Vector search: find the passages closest in meaning to a question.

python -m app.search "How does dense retrieval differ from BM25?"
"""

import sys

from app.db import connect
from app.embedder import embed_query

TOP_K = 5


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    vector = embed_query(question)
    with connect() as conn:
        # Ordering by <=> is what lets PostgreSQL use the HNSW index
        rows = conn.execute(
            "SELECT c.id, d.file_name, c.page, c.content,"
            " c.embedding <=> %s AS distance"
            " FROM chunks c JOIN documents d ON d.id = c.document_id"
            " WHERE c.embedding IS NOT NULL"
            " ORDER BY distance LIMIT %s",
            (vector, top_k),
        ).fetchall()
    return [
        # similarity = 1 - distance, so higher means closer
        {
            "id": chunk_id,
            "file": name,
            "page": page,
            "content": content,
            "score": 1 - distance,
        }
        for chunk_id, name, page, content, distance in rows
    ]


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python -m app.search "your question"')
        return
    sys.stdout.reconfigure(errors="replace")
    print_hits(search(question))


def print_hits(hits: list[dict]) -> None:
    for rank, hit in enumerate(hits, start=1):
        where = hit["file"] + (f", page {hit['page']}" if hit["page"] else "")
        snippet = " ".join(hit["content"].split())[:220]
        print(f"\n{rank}. [{hit['score']:.3f}] {where}\n   {snippet}...")


if __name__ == "__main__":
    main()
