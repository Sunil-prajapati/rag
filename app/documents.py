"""Removes a document from everywhere the app keeps it."""

from pathlib import Path

from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import qdrant_store
from app.config import ROOT, VECTOR_STORE
from app.db import connect

QDRANT_LEFT_BEHIND = (
    "Qdrant could not be reached, so it may still hold a copy."
    " Run python -m app.qdrant_store while it is running."
)


def delete_document(document_id: int, root: Path = ROOT) -> dict | None:
    """Delete the file, its rows and its copy in Qdrant. None if there is no
    such document.

    The rows are deleted last: if an earlier step fails, the document stays
    listed and deleting it can simply be tried again.
    """
    warnings = []
    with connect() as conn:  # an error inside this block undoes the changes
        row = conn.execute(
            "SELECT file_name, file_path FROM documents WHERE id = %s", (document_id,)
        ).fetchone()
        if row is None:
            return None
        name, file_path = row
        chunk_ids = [
            chunk_id
            for (chunk_id,) in conn.execute(
                "SELECT id FROM chunks WHERE document_id = %s", (document_id,)
            ).fetchall()
        ]

        # The file too, or the next "python -m app.ingest" would bring it back.
        # Never delete anything outside data/, whatever the database says.
        path = (root / file_path).resolve()
        if path.is_relative_to((root / "data").resolve()):
            path.unlink(missing_ok=True)

        try:
            qdrant_store.remove(chunk_ids)
        except (ResponseHandlingException, UnexpectedResponse):
            if VECTOR_STORE == "qdrant":
                raise  # Qdrant is what gets searched, so do not carry on
            warnings.append(QDRANT_LEFT_BEHIND)

        # Its chunks go with it (ON DELETE CASCADE)
        conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    return {"file": name, "chunks": len(chunk_ids), "warnings": warnings}
