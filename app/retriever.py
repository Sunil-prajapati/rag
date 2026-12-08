"""One place that decides how passages are found.

Set SEARCH_METHOD in .env to change what the app uses. The evaluation script
can run any of them by name.
"""

from app import hybrid_search, keyword_search, search
from app.config import SEARCH_METHOD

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


def retrieve(question: str, top_k: int = search.TOP_K) -> list[dict]:
    return RETRIEVERS[SEARCH_METHOD](question, top_k)
