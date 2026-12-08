"""Qdrant as a second search engine, used when VECTOR_STORE=qdrant.

python -m app.qdrant_store                  copy the chunks into Qdrant
python -m app.qdrant_store "your question"  hybrid search in Qdrant

PostgreSQL stays the place where documents and chunks are saved. sync() copies
the chunks and their vectors into Qdrant, which then does all the searching.
Each point has two vectors: "dense" (the same embedding as in pgvector) and
"words" (a sparse vector for BM25 keyword search, built by the Qdrant server).
"""

import sys
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.config import QDRANT_COLLECTION, QDRANT_URL
from app.db import connect
from app.embedder import embed_query
from app.hybrid_search import CANDIDATES, RRF_K
from app.search import TOP_K, print_hits

DENSE, WORDS = "dense", "words"
BATCH = 64


@lru_cache  # one connection for the whole program
def client() -> QdrantClient:
    # cloud_inference=True sends plain text to the server, which turns it into
    # the BM25 vector itself. Nothing goes outside this computer.
    return QdrantClient(url=QDRANT_URL, cloud_inference=True, timeout=30)


def bm25(text: str) -> models.Document:
    return models.Document(text=text, model="qdrant/bm25")


def ensure_collection() -> None:
    if client().collection_exists(QDRANT_COLLECTION):
        return
    client().create_collection(
        QDRANT_COLLECTION,
        vectors_config={
            DENSE: models.VectorParams(size=384, distance=models.Distance.COSINE)
        },
        # IDF makes rare words count for more, which BM25 needs
        sparse_vectors_config={
            WORDS: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def sync() -> int:
    """Make Qdrant hold exactly the embedded chunks that PostgreSQL has."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT c.id, d.file_name, c.page, c.content, c.embedding"
            " FROM chunks c JOIN documents d ON d.id = c.document_id"
            " WHERE c.embedding IS NOT NULL ORDER BY c.id"
        ).fetchall()

    ensure_collection()
    for first in range(0, len(rows), BATCH):
        client().upsert(
            QDRANT_COLLECTION,
            points=[
                models.PointStruct(
                    id=chunk_id,
                    vector={DENSE: embedding.to_list(), WORDS: bm25(content)},
                    payload={"file": name, "page": page, "content": content},
                )
                for chunk_id, name, page, content, embedding in rows[
                    first : first + BATCH
                ]
            ],
            wait=True,
        )
    # Remove chunks that no longer exist (an ingested file gets new ids)
    keep = models.HasIdCondition(has_id=[row[0] for row in rows])
    client().delete(
        QDRANT_COLLECTION,
        points_selector=models.FilterSelector(filter=models.Filter(must_not=[keep])),
        wait=True,
    )
    return len(rows)


def remove(chunk_ids: list[int]) -> None:
    """Delete the copies of these chunks, if there are any."""
    if chunk_ids and client().collection_exists(QDRANT_COLLECTION):
        client().delete(
            QDRANT_COLLECTION,
            points_selector=models.PointIdsList(points=chunk_ids),
            wait=True,
        )


def count() -> int:
    if not client().collection_exists(QDRANT_COLLECTION):
        return 0
    return client().count(QDRANT_COLLECTION, exact=True).count


def query(top_k: int, **how) -> list[dict]:
    """Run a Qdrant query and return hits shaped like the other searches."""
    if not client().collection_exists(QDRANT_COLLECTION):
        return []
    points = client().query_points(QDRANT_COLLECTION, limit=top_k, **how).points
    return [{"id": p.id, **p.payload, "score": p.score} for p in points]


def vector_search(question: str, top_k: int = TOP_K) -> list[dict]:
    return query(top_k, query=embed_query(question).tolist(), using=DENSE)


def keyword_search(question: str, top_k: int = TOP_K) -> list[dict]:
    return query(top_k, query=bm25(question), using=WORDS)


def hybrid_search(question: str, top_k: int = TOP_K) -> list[dict]:
    """Both searches and the RRF merge happen inside Qdrant, in one request."""
    return query(
        top_k,
        prefetch=[
            models.Prefetch(
                query=embed_query(question).tolist(), using=DENSE, limit=CANDIDATES
            ),
            models.Prefetch(query=bm25(question), using=WORDS, limit=CANDIDATES),
        ],
        # Qdrant counts ranks from 0, we count from 1, hence the + 1
        query=models.RrfQuery(rrf=models.Rrf(k=RRF_K + 1)),
    )


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    sys.stdout.reconfigure(errors="replace")
    if question:
        print_hits(hybrid_search(question))
    else:
        print(f"Qdrant now holds {sync()} chunks")


if __name__ == "__main__":
    main()
