"""How do chunk size and overlap change retrieval?

python -m app.chunk_experiment                      compare all settings
python -m app.chunk_experiment --name chunk-sizes   compare and save

Chunks and vectors are kept in memory, so the database is not changed.
Only the dev questions are used.
"""

import argparse
import json
import sys
from datetime import date
from functools import lru_cache

import numpy as np

from app.chunker import CHUNK_TOKENS, OVERLAP_TOKENS, chunk_text, count_tokens
from app.config import EMBEDDING_MODEL, ROOT
from app.embedder import embed_passages, embed_query, is_too_long
from app.evaluate import LOOK_DEPTH, RESULTS, TOP_K, evaluate, first_correct_rank
from app.loader import SUPPORTED, load_pages
from app.testset import load, matches

# (chunk tokens, overlap tokens). The model reads at most 512 tokens.
SETTINGS = [(256, 0), (256, 40), (400, 0), (400, 60), (500, 0), (500, 75)]
CURRENT = (CHUNK_TOKENS, OVERLAP_TOKENS)  # what the database uses now

# Five large chunks hold more text than five small ones, so settings are also
# compared by how often the answer fits in the same amount of text.
BUDGET_TOKENS = 2000

# A question has the same vector in every setting, so embed it only once
query_vector = lru_cache(maxsize=None)(embed_query)


def load_corpus() -> list[tuple[str, int | None, str]]:
    files = sorted(
        p for p in (ROOT / "data").rglob("*") if p.suffix.lower() in SUPPORTED
    )
    return [(p.name, page, text) for p in files for page, text in load_pages(p)]


def make_chunks(corpus, size: int, overlap: int) -> list[dict]:
    return [
        {
            "file": file,
            "page": page,
            "content": content,
            "tokens": sum(count_tokens(content.split())),
        }
        for file, page, text in corpus
        for content in chunk_text(text, size, overlap)
    ]


def make_retriever(chunks: list[dict]):
    """The same ranking as app/search.py, but over a list instead of a table."""
    vectors = embed_passages([c["content"] for c in chunks])

    def retrieve(question: str, top_k: int) -> list[dict]:
        # Vectors have length 1, so the dot product is the cosine similarity
        scores = vectors @ query_vector(question)
        best = np.argsort(-scores, kind="stable")[:top_k]
        return [{**chunks[i], "score": float(scores[i])} for i in best]

    return retrieve


def within_budget(hits: list[dict], evidence: list[dict], budget: int) -> bool:
    """Is the first correct passage reached before `budget` tokens are used?"""
    rank = first_correct_rank(hits, evidence)
    return rank is not None and sum(h["tokens"] for h in hits[:rank]) <= budget


def run(corpus, questions: list[dict], size: int, overlap: int) -> dict:
    chunks = make_chunks(corpus, size, overlap)
    retrieve = make_retriever(chunks)
    result = evaluate(questions, retrieve)

    answerable = [q for q in questions if q["type"] != "unanswerable"]
    fits = [
        q["id"]
        for q in answerable
        if within_budget(
            retrieve(q["question"], LOOK_DEPTH), q["evidence"], BUDGET_TOKENS
        )
    ]
    return {
        "chunk_tokens": size,
        "overlap_tokens": overlap,
        "chunks": len(chunks),
        "mean_tokens": round(sum(c["tokens"] for c in chunks) / len(chunks)),
        "too_long_for_model": sum(is_too_long(c["content"]) for c in chunks),
        # Every labelled quote was cut by a chunk edge, so no chunk can match
        "no_matching_chunk": [
            q["id"]
            for q in answerable
            if not any(matches(c, e) for c in chunks for e in q["evidence"])
        ],
        "within_budget": round(len(fits) / len(answerable), 3),
        **result,
    }


def found(result: dict) -> set[str]:
    return {r["id"] for r in result["rows"] if r["rank"] and r["rank"] <= TOP_K}


def report(results: list[dict]) -> None:
    print(
        f"\n{'size':>5} {'overlap':>7} {'chunks':>6} {'avg':>4}"
        f" {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'mrr@5':>6}"
        f" {f'in {BUDGET_TOKENS} tok':>11}"
    )
    for r in results:
        now = " (now)" if (r["chunk_tokens"], r["overlap_tokens"]) == CURRENT else ""
        print(
            f"{r['chunk_tokens']:>5} {r['overlap_tokens']:>7} {r['chunks']:>6}"
            f" {r['mean_tokens']:>4} {r['hit@1']:>6.1%} {r['hit@3']:>6.1%}"
            f" {r[f'hit@{TOP_K}']:>6.1%} {r[f'mrr@{TOP_K}']:>6.3f}"
            f" {r['within_budget']:>11.1%}{now}"
        )

    current = next(
        r for r in results if (r["chunk_tokens"], r["overlap_tokens"]) == CURRENT
    )
    print(f"\nTop {TOP_K} compared with {CURRENT[0]}/{CURRENT[1]}")
    for r in results:
        if r is current:
            continue
        gained = ", ".join(sorted(found(r) - found(current))) or "none"
        lost = ", ".join(sorted(found(current) - found(r))) or "none"
        print(
            f"  {r['chunk_tokens']}/{r['overlap_tokens']}:"
            f" gained {gained}; lost {lost}"
        )

    for r in results:
        name = f"{r['chunk_tokens']}/{r['overlap_tokens']}"
        if r["no_matching_chunk"]:
            print(f"{name}: quote cut by chunk edges: {r['no_matching_chunk']}")
        if r["too_long_for_model"]:
            print(f"{name}: {r['too_long_for_model']} chunks too long for the model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare chunk sizes")
    parser.add_argument("--name", help="save the results as eval/results/NAME.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    target = RESULTS / f"{args.name}.json" if args.name else None
    if target and target.exists():
        sys.exit(f"{target.name} already exists. Choose another --name.")

    corpus = load_corpus()
    questions = [q for q in load() if q["split"] == "dev"]
    results = []
    for size, overlap in SETTINGS:
        print(f"running {size}/{overlap} ...", flush=True)
        results.append(run(corpus, questions, size, overlap))
    report(results)

    if target:
        setup = {
            "date": date.today().isoformat(),
            "split": "dev",
            "retriever": "vector (in memory)",
            "embedding_model": EMBEDDING_MODEL,
            "documents": len({file for file, _, _ in corpus}),
            "budget_tokens": BUDGET_TOKENS,
        }
        RESULTS.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"setup": setup, "settings": results}, indent=2, ensure_ascii=False
        )
        target.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved to eval/results/{target.name}")


if __name__ == "__main__":
    main()
