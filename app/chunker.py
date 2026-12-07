"""Step 2 of ingestion: split text into overlapping chunks."""

import re

CHUNK_WORDS = 300
OVERLAP_WORDS = 50


def chunk_text(
    text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS
) -> list[str]:
    """Each chunk has up to `size` words and repeats the last `overlap`
    words of the chunk before it."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    # Remember where each word is, so a chunk keeps the original formatting
    words = list(re.finditer(r"\S+", text))
    chunks = []
    for start in range(0, len(words), size - overlap):
        window = words[start : start + size]
        chunks.append(text[window[0].start() : window[-1].end()])
        if start + size >= len(words):
            break  # this chunk already reached the end
    return chunks
