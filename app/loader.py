"""Step 1 of ingestion: read a file and clean its text."""

import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".md"}


def clean_pdf_text(text: str) -> str:
    """PDFs store lines as they look on screen, not as sentences."""
    # PostgreSQL rejects the NUL character
    text = text.replace("\x00", "")
    # Drop broken characters that cannot be saved as UTF-8
    text = text.encode("utf-8", "ignore").decode("utf-8")
    # Turn special joined letters (such as the single "fi" sign) into normal ones
    text = unicodedata.normalize("NFKC", text)
    # Rejoin words split at a line end: "retrie-\nval" -> "retrieval"
    # (a real hyphen that falls at a line end is lost too)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    # All remaining line breaks and repeated spaces become one space
    return re.sub(r"\s+", " ", text).strip()


def load_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs. Markdown has no pages, so None."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return [
            (number, clean_pdf_text(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
    # Markdown is already clean; keep its line breaks and code blocks
    return [(None, path.read_text(encoding="utf-8-sig").strip())]
