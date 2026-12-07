"""Step 3 of ingestion: save the chunks of every file in data/.

python -m app.ingest --preview   show what would be saved, change nothing
python -m app.ingest             save to the database
"""

import sys
from pathlib import Path

from app.chunker import chunk_text
from app.config import ROOT
from app.db import connect
from app.loader import SUPPORTED, load_pages


def build_chunks(path: Path) -> list[tuple[int | None, str]]:
    """Chunks never cross a page, so each one has exactly one page to cite."""
    chunks = []
    for page, text in load_pages(path):
        if page is not None and not text:
            print(f"  warning: {path.name} page {page} has no text (scan or image?)")
        chunks.extend((page, chunk) for chunk in chunk_text(text))
    return chunks


def save(path: Path, chunks: list[tuple[int | None, str]]) -> None:
    """One transaction per file: either all of it is saved or none of it."""
    file_path = path.relative_to(ROOT).as_posix()
    with connect() as conn:
        # Running ingestion again replaces the file instead of duplicating it.
        # Deleting the document also deletes its chunks (ON DELETE CASCADE).
        conn.execute("DELETE FROM documents WHERE file_path = %s", (file_path,))
        document_id = conn.execute(
            "INSERT INTO documents (file_name, file_path) VALUES (%s, %s) RETURNING id",
            (path.name, file_path),
        ).fetchone()[0]
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, content)"
                " VALUES (%s, %s, %s, %s)",
                [
                    (document_id, index, page, content)
                    for index, (page, content) in enumerate(chunks)
                ],
            )


def main() -> None:
    preview = "--preview" in sys.argv[1:]
    # PDF text can contain characters the Windows console cannot show
    sys.stdout.reconfigure(errors="replace")

    files = sorted(
        p for p in (ROOT / "data").rglob("*") if p.suffix.lower() in SUPPORTED
    )
    if not files:
        print("No PDF or Markdown files found in data/")
        return

    total = 0
    for path in files:
        chunks = build_chunks(path)
        if not chunks:
            print(f"{path.name}: no text found, skipped")
            continue
        total += len(chunks)
        print(f"{path.name}: {len(chunks)} chunks")
        if preview:
            page, content = chunks[0]
            print(f"  first chunk (page {page}): {content[:200]!r}\n")
        else:
            save(path, chunks)

    action = "would be saved" if preview else "saved"
    print(f"Total: {total} chunks from {len(files)} files {action}")


if __name__ == "__main__":
    main()
