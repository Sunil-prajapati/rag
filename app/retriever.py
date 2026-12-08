"""One place that decides how passages are found.

Set VECTOR_STORE, SEARCH_METHOD and RERANK in .env to change what the app
uses. The evaluation script can run any combination.
"""

from app import hybrid_search, keyword_search, qdrant_store, search
from app.config import RERANK, SEARCH_METHOD, VECTOR_STORE
from app.reranker import with_rerank

STORES = {
    "pgvector": {
        "vector": search.search,
        "keyword": keyword_search.search,
        "hybrid": hybrid_search.search,
    },
    "qdrant": {
        "vector": qdrant_store.vector_search,
        "keyword": qdrant_store.keyword_search,
        "hybrid": qdrant_store.hybrid_search,
    },
}
METHODS = list(STORES["pgvector"])

# Fail when the program starts, not when the first question arrives
if VECTOR_STORE not in STORES:
    raise ValueError(
        f"VECTOR_STORE is {VECTOR_STORE!r}. Use one of: {', '.join(STORES)}"
    )
if SEARCH_METHOD not in METHODS:
    raise ValueError(
        f"SEARCH_METHOD is {SEARCH_METHOD!r}. Use one of: {', '.join(METHODS)}"
    )


def build(method: str, rerank: bool, store: str = VECTOR_STORE):
    """A function (question, top_k) that returns passages."""
    function = STORES[store][method]
    return with_rerank(function) if rerank else function


def retrieve(question: str, top_k: int = search.TOP_K) -> list[dict]:
    return build(SEARCH_METHOD, RERANK)(question, top_k)
