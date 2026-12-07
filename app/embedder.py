"""Turns text into vectors. Used for both chunks and questions."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL

# The BGE model authors recommend this in front of short search questions,
# but not in front of the passages being searched.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache  # loading the model takes a few seconds, so do it once
def get_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> np.ndarray:
    return get_model().encode(texts, batch_size=16, normalize_embeddings=True)


def embed_query(question: str) -> np.ndarray:
    return get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)


def is_too_long(text: str) -> bool:
    """True if the model would silently ignore the end of this text."""
    model = get_model()
    ids = model.tokenizer(text, verbose=False)["input_ids"]
    return len(ids) > model.max_seq_length
