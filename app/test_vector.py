"""Day 1 check: insert vectors, then search them.

Run it with: python -m app.test_vector

The vectors are made up by hand so you can predict the result.
From Day 3, an embedding model creates them from real text.
"""

import numpy as np

from app.db import connect


def make_vector(x: float, y: float) -> np.ndarray:
    """A 384-number vector where only the first two numbers are used."""
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = x
    vector[1] = y
    return vector


def main() -> None:
    samples = [
        ("text about cats", make_vector(1.0, 0.0)),
        ("text about pets in general", make_vector(0.7, 0.7)),
        ("text about cars", make_vector(0.0, 1.0)),
    ]
    question = make_vector(0.9, 0.1)  # points almost the same way as "cats"

    with connect() as conn:
        document_id = conn.execute(
            "INSERT INTO documents (file_name, file_path) VALUES (%s, %s) RETURNING id",
            ("test.txt", "test://day1"),
        ).fetchone()[0]

        for index, (content, embedding) in enumerate(samples):
            conn.execute(
                "INSERT INTO chunks (document_id, chunk_index, content, embedding)"
                " VALUES (%s, %s, %s, %s)",
                (document_id, index, content, embedding),
            )

        # <=> is cosine distance: smaller means more similar
        rows = conn.execute(
            "SELECT content, embedding <=> %s AS distance FROM chunks"
            " WHERE document_id = %s ORDER BY distance",
            (question, document_id),
        ).fetchall()

        for content, distance in rows:
            print(f"{distance:.4f}  {content}")

        conn.rollback()  # remove the test rows again

    assert rows[0][0] == "text about cats", "Unexpected search order"
    print("Day 1 check passed")


if __name__ == "__main__":
    main()
