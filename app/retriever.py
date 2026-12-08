"""One place that decides how passages are found.

Set SEARCH_METHOD and RERANK in .env to change what the app uses. The
evaluation script can run any combination.
"""

from app import hybrid_search, keyword_search, search
from app.config import RERANK, SEARCH_METHOD
from app.reranker import with_rerank

RETRIEVERS = {
    "vector": search.search,
    "keyword": keyword_search.search,
    "hybrid": hybrid_search.search,
}

# Fail when the program starts, not when the first question arrives
if SEARCH_METHOD not in RETRIEVERS:
    raise ValueError(
        f"SEARCH_METHOD is {SEARCH_METHOD!r}. Use one of: {', '.join(RETRIEVERS)}"
    )


def build(method: str, rerank: bool):
    """A function (question, top_k) that returns passages."""
    return with_rerank(RETRIEVERS[method]) if rerank else RETRIEVERS[method]


def retrieve(question: str, top_k: int = search.TOP_K) -> list[dict]:
    return build(SEARCH_METHOD, RERANK)(question, top_k)
