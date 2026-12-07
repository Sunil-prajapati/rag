"""Step 2 of ingestion: split text into overlapping chunks.

Size is counted in tokens, the pieces the embedding model actually reads.
One word can be one token, or many (code, formulas, web addresses).
"""

import re
from functools import lru_cache

from transformers import AutoTokenizer

from app.config import EMBEDDING_MODEL

CHUNK_TOKENS = 400  # leaves room below the model's limit of 512
OVERLAP_TOKENS = 60


@lru_cache  # load the tokenizer only once
def get_tokenizer():
    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL)


def count_tokens(words: list[str]) -> list[int]:
    """Number of tokens in each word."""
    encoded = get_tokenizer()(words, add_special_tokens=False, verbose=False)
    return [len(ids) for ids in encoded["input_ids"]]


def chunk_text(
    text: str, size: int = CHUNK_TOKENS, overlap: int = OVERLAP_TOKENS
) -> list[str]:
    """Each chunk has up to `size` tokens and repeats up to `overlap` tokens
    from the chunk before it. Words are never cut in half."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    # Remember where each word is, so a chunk keeps the original formatting
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []
    tokens = count_tokens([w.group() for w in words])

    chunks = []
    start = 0
    while True:
        # Add words until the next one would not fit
        end, total = start + 1, tokens[start]
        while end < len(words) and total + tokens[end] <= size:
            total += tokens[end]
            end += 1
        chunks.append(text[words[start].start() : words[end - 1].end()])
        if end == len(words):
            return chunks

        # Step back from the end to create the overlap, always moving forward
        next_start, repeated = end, 0
        while next_start - 1 > start and repeated + tokens[next_start - 1] <= overlap:
            next_start -= 1
            repeated += tokens[next_start]
        start = next_start
