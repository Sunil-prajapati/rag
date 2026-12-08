"""Hybrid search: merge vector search and keyword search.

python -m app.hybrid_search "What distance does the triplet objective use?"

The two searches score on different scales, so their scores cannot be added.
Reciprocal Rank Fusion (RRF) uses only the positions: a passage gets
1 / (k + rank) from each list it appears in, and the parts are added.
"""

import sys

from app import keyword_search, search as vector_search
from app.search import TOP_K, print_hits

CANDIDATES = 30  # how many results to take from each search before merging
RRF_K = 60  # the usual value; larger makes the top ranks matter less


def fuse(lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Merge ranked lists. Passages are recognised by their "id"."""
    scores, passages = {}, {}
    for results in lists:
        for rank, hit in enumerate(results, start=1):
            scores[hit["id"]] = scores.get(hit["id"], 0.0) + 1 / (k + rank)
            passages.setdefault(hit["id"], hit)
    # Equal scores are common (rank 1 in one list only), so break ties by id
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [{**passages[i], "score": scores[i]} for i in order]


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    lists = [
        vector_search.search(question, CANDIDATES),
        keyword_search.search(question, CANDIDATES),
    ]
    return fuse(lists)[:top_k]


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python -m app.hybrid_search "your question"')
        return
    sys.stdout.reconfigure(errors="replace")
    print_hits(search(question))


if __name__ == "__main__":
    main()
