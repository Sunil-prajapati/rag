"""Fills in the embedding of every chunk that does not have one yet.

Run it after ingestion: python -m app.embed
"""

import time

from app import qdrant_store
from app.config import VECTOR_STORE
from app.db import connect
from app.embedder import embed_passages, is_too_long

BATCH = 32


def embed_pending() -> int:
    """Embed every chunk without a vector and return how many there were."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, content FROM chunks WHERE embedding IS NULL ORDER BY id"
        ).fetchall()

        too_long = sum(is_too_long(content) for _, content in rows)
        if too_long:
            print(f"warning: {too_long} chunks are too long and will be cut off")

        for first in range(0, len(rows), BATCH):
            batch = rows[first : first + BATCH]
            vectors = embed_passages([content for _, content in batch])
            with conn.cursor() as cursor:
                cursor.executemany(
                    "UPDATE chunks SET embedding = %s WHERE id = %s",
                    [(vector, row[0]) for vector, row in zip(vectors, batch)],
                )
            conn.commit()  # if stopped, the next run continues from here
            print(f"{first + len(batch)} / {len(rows)}")

    # Also when nothing was new: re-ingesting removes chunks Qdrant still has
    if VECTOR_STORE == "qdrant":
        print(f"Copied {qdrant_store.sync()} chunks to Qdrant")

    return len(rows)


def main() -> None:
    started = time.perf_counter()
    count = embed_pending()
    if count:
        print(f"Embedded {count} chunks in {time.perf_counter() - started:.0f} s")
    else:
        print("Nothing to do: every chunk already has an embedding")


if __name__ == "__main__":
    main()
