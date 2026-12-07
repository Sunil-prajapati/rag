"""The test set: questions with the passages that answer them.

python -m app.testset          check every label against your files
python -m app.testset --show   print the questions and quotes for review

A label is a file, a page and a short quote, not a chunk id, so it stays
valid when the chunk size changes.
"""

import json
import re
import sys
from collections import Counter

from app.config import ROOT
from app.ingest import build_chunks
from app.loader import load_pages

PATH = ROOT / "eval" / "questions.json"
TYPES = {"fact", "paraphrase", "exact", "unanswerable"}
MAX_QUOTE_WORDS = 15


def load() -> list[dict]:
    return json.loads(PATH.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    """Ignore capital letters and differences in spaces and line breaks."""
    return re.sub(r"\s+", " ", text).strip().lower()


def matches(hit: dict, evidence: dict) -> bool:
    """Does this retrieved passage contain the labelled quote?"""
    return (
        hit["file"] == evidence["file"]
        and hit["page"] == evidence["page"]
        and normalize(evidence["quote"]) in normalize(hit["content"])
    )


def check(questions: list[dict]) -> list[str]:
    problems = []
    for field in ("id", "question"):
        counts = Counter(q[field] for q in questions)
        problems += [f"duplicate {field}: {v}" for v, n in counts.items() if n > 1]

    pages, chunks = {}, {}  # each file is read once
    for q in questions:
        name = q["id"]
        if q["type"] not in TYPES or q["split"] not in {"dev", "test"}:
            problems.append(f"{name}: unknown type or split")
        if (q["type"] == "unanswerable") != (not q["evidence"]):
            problems.append(f"{name}: only unanswerable questions have no evidence")

        for evidence in q["evidence"]:
            file, page, quote = evidence["file"], evidence["page"], evidence["quote"]
            path = ROOT / "data" / file
            if not path.exists():
                problems.append(f"{name}: data/{file} does not exist")
                continue
            if file not in pages:
                pages[file] = dict(load_pages(path))
                chunks[file] = build_chunks(path)

            wanted = normalize(quote)
            if len(quote.split()) > MAX_QUOTE_WORDS:
                problems.append(f"{name}: quote is longer than {MAX_QUOTE_WORDS} words")
            if wanted not in normalize(pages[file].get(page, "")):
                problems.append(f"{name}: quote not on page {page} of {file}: {quote!r}")
            elif not any(matches({"file": file, "page": p, "content": c}, evidence)
                         for p, c in chunks[file]):
                problems.append(f"{name}: quote is split between chunks: {quote!r}")
    return problems


def show(questions: list[dict]) -> None:
    for q in questions:
        print(f"\n{q['id']} [{q['split']}, {q['type']}] {q['question']}")
        for e in q["evidence"]:
            page = f" p.{e['page']}" if e["page"] else ""
            print(f"    {e['file']}{page}: \"{e['quote']}\"")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    questions = load()
    if "--show" in sys.argv[1:]:
        show(questions)
        return

    problems = check(questions)
    splits = Counter(q["split"] for q in questions)
    types = Counter(q["type"] for q in questions)
    print(f"{len(questions)} questions: {dict(splits)}")
    print(f"types: {dict(types)}")
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print("All quotes were found on their pages and inside a chunk")


if __name__ == "__main__":
    main()
