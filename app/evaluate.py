"""Scores retrieval on the test set. No LLM is used.

python -m app.evaluate                          score vector search
python -m app.evaluate --retriever keyword      score keyword search
python -m app.evaluate --retriever hybrid       score hybrid search
python -m app.evaluate --retriever hybrid --rerank   also re-rank (slow)
python -m app.evaluate --retriever hybrid --store qdrant   search in Qdrant
python -m app.evaluate --compare baseline       also show what differs
python -m app.evaluate --name baseline          score and save the result

hit@k : share of questions with a correct passage in the top k
MRR@k : average of 1/rank of the first correct passage (0 if not in top k)
"""

import argparse
import json
import sys
import time
from datetime import date

from app import hybrid_search, keyword_search, qdrant_store, reranker
from app.chunker import CHUNK_TOKENS, OVERLAP_TOKENS
from app.config import EMBEDDING_MODEL, RERANKER_MODEL, ROOT
from app.db import connect
from app.retriever import METHODS, STORES, build
from app.testset import load, matches

TOP_K = 5
LOOK_DEPTH = 30  # how far down to look, to see where a missed answer ended up
RESULTS = ROOT / "eval" / "results"


def first_correct_rank(hits: list[dict], evidence: list[dict]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(matches(hit, item) for item in evidence):
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None], k: int) -> float:
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def evaluate(questions: list[dict], retrieve) -> dict:
    """`retrieve(question, top_k)` is the search method being tested."""
    rows = []
    for q in questions:
        hits = retrieve(q["question"], LOOK_DEPTH)
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "rank": first_correct_rank(hits, q["evidence"]),
                "top_score": round(float(hits[0]["score"]), 3) if hits else None,
            }
        )

    # Unanswerable questions have no correct passage, so they are not ranked
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    ranks = [r["rank"] for r in answerable]
    by_type = {}
    for kind in sorted({r["type"] for r in answerable}):
        group = [r["rank"] for r in answerable if r["type"] == kind]
        by_type[kind] = {
            "questions": len(group),
            f"hit@{TOP_K}": round(hit_rate(group, TOP_K), 3),
            f"mrr@{TOP_K}": round(mrr(group, TOP_K), 3),
        }
    return {
        "questions": len(answerable),
        "hit@1": round(hit_rate(ranks, 1), 3),
        "hit@3": round(hit_rate(ranks, 3), 3),
        f"hit@{TOP_K}": round(hit_rate(ranks, TOP_K), 3),
        f"mrr@{TOP_K}": round(mrr(ranks, TOP_K), 3),
        "by_type": by_type,
        "rows": rows,
    }


def report(result: dict) -> None:
    n = result["questions"]
    print(f"\n{n} answerable questions")
    for key in ("hit@1", "hit@3", f"hit@{TOP_K}"):
        print(f"  {key:7} {result[key]:6.1%}  ({round(result[key] * n)} of {n})")
    print(f"  mrr@{TOP_K}   {result[f'mrr@{TOP_K}']:.3f}")

    print("\nBy question type")
    for kind, s in result["by_type"].items():
        print(
            f"  {kind:11} n={s['questions']:<3} hit@{TOP_K} {s[f'hit@{TOP_K}']:6.1%}"
            f"  mrr@{TOP_K} {s[f'mrr@{TOP_K}']:.3f}"
        )

    print(f"\nNot in the top {TOP_K}")
    for r in result["rows"]:
        if r["type"] == "unanswerable" or (r["rank"] and r["rank"] <= TOP_K):
            continue
        where = f"rank {r['rank']}" if r["rank"] else "not among the results"
        print(f"  {r['id']} ({where}) {r['question']}")

    # Can the similarity score alone tell that there is no answer?
    for label, wanted in (("answerable", False), ("unanswerable", True)):
        scores = [
            r["top_score"]
            for r in result["rows"]
            # None means the search returned nothing at all
            if (r["type"] == "unanswerable") == wanted and r["top_score"] is not None
        ]
        if scores:
            print(f"\nTop score, {label}: {min(scores):.3f} to {max(scores):.3f}")


def found(result: dict) -> set[str]:
    """Questions with a correct passage in the top results."""
    return {r["id"] for r in result["rows"] if r["rank"] and r["rank"] <= TOP_K}


def compare(result: dict, other: dict, name: str) -> None:
    mine, theirs = found(result), found(other)
    answerable = {r["id"] for r in result["rows"] if r["type"] != "unanswerable"}
    print(f"\nCompared with {name} (top {TOP_K})")
    for label, ids in (
        ("only this run finds", mine - theirs),
        (f"only {name} finds", theirs - mine),
        ("neither finds", answerable - mine - theirs),
    ):
        print(f"  {label}: {', '.join(sorted(ids)) or 'none'}")
    print(f"  at least one finds: {len(mine | theirs)} of {len(answerable)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score retrieval on the test set")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--retriever", choices=METHODS, default="vector")
    parser.add_argument("--store", choices=STORES, default="pgvector")
    parser.add_argument("--rerank", action="store_true", help="re-rank the results")
    parser.add_argument("--compare", help="a saved result to compare with")
    parser.add_argument("--name", help="save the result as eval/results/NAME.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    target = RESULTS / f"{args.name}.json" if args.name else None
    if target and target.exists():
        sys.exit(f"{target.name} already exists. Choose another --name.")
    other = None
    if args.compare:
        saved = RESULTS / f"{args.compare}.json"
        if not saved.exists():
            sys.exit(f"{saved.name} does not exist in eval/results/.")
        other = json.loads(saved.read_text(encoding="utf-8"))
        if other["setup"]["split"] != args.split:
            sys.exit(f"{saved.name} used another split, so it cannot be compared.")
    if args.split == "test":
        print("Using the held-out questions. Do not tune the system on these results.")

    # Remember what was measured, so results can be compared fairly later
    with connect() as conn:
        documents, chunks = conn.execute(
            "SELECT count(DISTINCT document_id), count(*) FROM chunks"
            " WHERE embedding IS NOT NULL"
        ).fetchone()
    if args.store == "qdrant" and qdrant_store.count() != chunks:
        sys.exit(
            f"Qdrant holds {qdrant_store.count()} chunks, PostgreSQL {chunks}."
            " Run: python -m app.qdrant_store"
        )

    # Record the settings that affect the chosen method
    method = {}
    if args.retriever != "keyword":
        method["embedding_model"] = EMBEDDING_MODEL
    if args.retriever != "vector":
        method["ranking"] = (
            keyword_search.RANKING if args.store == "pgvector" else "qdrant/bm25"
        )
    if args.retriever == "hybrid":
        method["candidates"] = hybrid_search.CANDIDATES
        method["rrf_k"] = hybrid_search.RRF_K
    if args.rerank:
        method["reranker"] = RERANKER_MODEL
        method["rerank_candidates"] = reranker.CANDIDATES
    setup = {
        "date": date.today().isoformat(),
        "split": args.split,
        "store": args.store,
        "retriever": args.retriever,
        **method,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "documents": documents,
        "chunks": chunks,
    }
    print(", ".join(f"{k}={v}" for k, v in setup.items()))

    questions = [q for q in load() if q["split"] == args.split]
    retrieve = build(args.retriever, args.rerank, args.store)
    retrieve(questions[0]["question"], LOOK_DEPTH)  # load models before timing
    start = time.perf_counter()
    result = evaluate(questions, retrieve)
    result["seconds_per_question"] = round(
        (time.perf_counter() - start) / len(questions), 2
    )
    report(result)
    print(f"\nTime per question: {result['seconds_per_question']} s")
    if other:
        compare(result, other, args.compare)

    if target:
        RESULTS.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"setup": setup, **result}, indent=2, ensure_ascii=False)
        target.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved to eval/results/{target.name}")


if __name__ == "__main__":
    main()
