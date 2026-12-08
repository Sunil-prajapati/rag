"""Merging, re-ranking and scoring, with made-up passages."""

from collections import Counter

from app import reranker
from app.evaluate import evaluate, hit_rate, mrr
from app.hybrid_search import fuse
from app.testset import load, matches


def hit(chunk_id, content="text", page=1):
    return {"id": chunk_id, "file": "a.pdf", "page": page, "content": content, "score": 0}


def test_fusion_rewards_passages_found_by_both_lists():
    a, b, c = hit(1), hit(2), hit(3)
    merged = fuse([[a, b], [b, c]], k=60)
    assert [h["id"] for h in merged] == [2, 1, 3]
    assert merged[0]["score"] == 1 / 62 + 1 / 61


def test_fusion_of_empty_lists_is_empty():
    assert fuse([[], []]) == []


class FakeModel:
    def predict(self, pairs, **_):
        return [len(passage) for _, passage in pairs]  # longer = better


def test_rerank_orders_by_the_model_score(monkeypatch):
    monkeypatch.setattr(reranker, "get_model", FakeModel)
    hits = [hit(1, "x"), hit(2, "xxx"), hit(3, "xx")]
    assert [h["id"] for h in reranker.rerank("q", hits, 2)] == [2, 3]
    assert reranker.rerank("q", [], 2) == []


def test_rerank_only_sees_the_candidates(monkeypatch):
    monkeypatch.setattr(reranker, "get_model", FakeModel)
    asked = []

    def search(question, top_k):
        asked.append(top_k)
        return [hit(i) for i in range(top_k)]

    assert len(reranker.with_rerank(search, candidates=3)("q", 30)) == 3
    assert asked == [3]


def test_metrics_worked_by_hand():
    ranks = [1, 2, None, 7]
    assert hit_rate(ranks, 1) == 0.25
    assert hit_rate(ranks, 5) == 0.5
    assert mrr(ranks, 5) == 0.375


def test_unanswerable_questions_are_not_ranked():
    evidence = [{"file": "a.pdf", "page": 1, "quote": "right words"}]
    questions = [
        {"id": "1", "type": "fact", "question": "q", "evidence": evidence},
        {"id": "2", "type": "unanswerable", "question": "q", "evidence": []},
    ]
    result = evaluate(questions, lambda q, k: [hit(1, "the RIGHT\n words")])
    assert result["questions"] == 1 and result["hit@5"] == 1.0


def test_a_match_needs_the_same_file_page_and_quote():
    evidence = {"file": "a.pdf", "page": 1, "quote": "Right  words"}
    assert matches(hit(1, "some right words here"), evidence)
    assert not matches(hit(1, "right words", page=2), evidence)
    assert not matches(hit(1, "wrong words"), evidence)


def test_the_question_file_is_well_formed():
    questions = load()
    assert len({q["id"] for q in questions}) == len(questions) == 50
    assert Counter(q["split"] for q in questions) == {"dev": 40, "test": 10}
    for q in questions:
        assert (q["type"] == "unanswerable") == (not q["evidence"])
