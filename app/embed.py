"""Fills in the embedding of every chunk that does not have one yet.

Run it after ingestion: python -m app.embed
"""

import time

from app.db import connect
from app.embedder import embed_passages, is_too_long

BATCH = 32


def main() -> None:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, content FROM chunks WHERE embedding IS NULL ORDER BY id"
        ).fetchall()
        if not rows:
            print("Nothing to do: every chunk already has an embedding")
            return

        too_long = sum(is_too_long(content) for _, content in rows)
        if too_long:
            print(f"warning: {too_long} chunks are too long and will be cut off")

        started = time.perf_counter()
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

    print(f"Embedded {len(rows)} chunks in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
