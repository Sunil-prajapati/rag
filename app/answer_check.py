"""Checks the answers, separately from retrieval. Uses the LLM, so it is slow.

python -m app.answer_check --split test --name answers-test

For each question it records whether a correct passage was retrieved, whether
the answer cited one, and whether the model said it does not know. It cannot
tell whether the answer's wording is right: read the saved answers for that.
"""

import argparse
import json
import sys
import time
from datetime import date

from app.ask import NO_ANSWER, answer_question
from app.config import LLM_MODEL, RERANK, SEARCH_METHOD, VECTOR_STORE
from app.evaluate import RESULTS
from app.llm import LLMError
from app.retriever import retrieve
from app.testset import load, matches


def says_unknown(answer: str) -> bool:
    return NO_ANSWER.rstrip(".").lower() in answer.replace("’", "'").lower()


def check(question: dict) -> dict:
    # Retrieval gives the same passages each time, so these are the ones sent
    hits = retrieve(question["question"])
    started = time.perf_counter()
    result = answer_question(question["question"])
    correct = {
        number
        for number, hit in enumerate(hits, start=1)
        if any(matches(hit, e) for e in question["evidence"])
    }
    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "answer": result["answer"],
        "cited": [s["number"] for s in result["sources"]],
        "correct_passages": sorted(correct),
        "cited_correct": any(s["number"] in correct for s in result["sources"]),
        "said_unknown": says_unknown(result["answer"]),
        "warnings": result["warnings"],
        "seconds": round(time.perf_counter() - started),
    }


def summary(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    return {
        "answerable": len(answerable),
        "correct_passage_retrieved": sum(bool(r["correct_passages"]) for r in answerable),
        "cited_a_correct_passage": sum(r["cited_correct"] for r in answerable),
        "wrongly_said_unknown": sum(r["said_unknown"] for r in answerable),
        "unanswerable": len(unanswerable),
        "correctly_said_unknown": sum(r["said_unknown"] for r in unanswerable),
        "with_warnings": sum(bool(r["warnings"]) for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the answers on the test set")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--name", help="save the result as eval/results/NAME.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    target = RESULTS / f"{args.name}.json" if args.name else None
    if target and target.exists():
        sys.exit(f"{target.name} already exists. Choose another --name.")

    questions = [q for q in load() if q["split"] == args.split][: args.limit]
    rows = []
    for question in questions:
        try:
            row = check(question)
        except LLMError as error:
            sys.exit(str(error))
        rows.append(row)
        print(f"\n{row['id']} ({row['seconds']} s) {row['question']}")
        print(f"  {row['answer']}")
        print(f"  cited {row['cited']}, correct passages {row['correct_passages']}")
        sys.stdout.flush()

    totals = summary(rows)
    print()
    for key, value in totals.items():
        print(f"{key}: {value}")

    if target:
        setup = {
            "date": date.today().isoformat(),
            "split": args.split,
            "model": LLM_MODEL,
            "store": VECTOR_STORE,
            "retriever": SEARCH_METHOD,
            "rerank": RERANK,
        }
        RESULTS.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"setup": setup, "summary": totals, "rows": rows},
            indent=2,
            ensure_ascii=False,
        )
        target.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved to eval/results/{target.name}")


if __name__ == "__main__":
    main()
