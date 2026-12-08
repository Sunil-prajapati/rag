"""Re-ranking: read the question and each passage together, then reorder.

Vector search compares two vectors made separately. A cross-encoder (the
re-ranker) reads the question and a passage as one input, which is more
accurate but far slower. So it only reorders the few passages a faster
search has already picked.
"""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import RERANKER_MODEL

# How many passages the first search hands to the re-ranker. On the dev questions
# 10 did as well as 30 and took about a third of the time.
CANDIDATES = 10


@lru_cache  # the model is about 1 GB, so load it only once
def get_model() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL, device="cpu", max_length=512)


def rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    if not hits:
        return []
    scores = get_model().predict(
        [(question, hit["content"]) for hit in hits],
        batch_size=8,
        show_progress_bar=False,
    )
    # sorted() keeps the first search's order when two scores are equal
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [{**hits[i], "score": float(scores[i])} for i in order[:top_k]]


def with_rerank(search, candidates: int = CANDIDATES):
    """Turn a search function into "search, then re-rank".

    It never returns more than `candidates` passages, however large top_k is,
    so the evaluation measures exactly what the app does.
    """

    def retrieve(question: str, top_k: int) -> list[dict]:
        return rerank(question, search(question, candidates), top_k)

    return retrieve
