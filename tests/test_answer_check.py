from app.answer_check import says_unknown, summary


def test_says_unknown_accepts_either_apostrophe():
    assert says_unknown("I don't know based on these documents.")
    assert says_unknown("I don’t know based on these documents")
    assert not says_unknown("The model has 12 layers [1].")


def row(kind, correct=(), cited_correct=False, unknown=False, warnings=()):
    return {
        "type": kind,
        "correct_passages": list(correct),
        "cited_correct": cited_correct,
        "said_unknown": unknown,
        "warnings": list(warnings),
    }


def test_summary_keeps_answerable_and_unanswerable_apart():
    totals = summary(
        [
            row("fact", correct=[1], cited_correct=True),
            row("paraphrase", unknown=True),
            row("unanswerable", unknown=True),
            row("unanswerable", warnings=["no citation"]),
        ]
    )
    assert totals == {
        "answerable": 2,
        "correct_passage_retrieved": 1,
        "cited_a_correct_passage": 1,
        "wrongly_said_unknown": 1,
        "unanswerable": 2,
        "correctly_said_unknown": 1,
        "with_warnings": 1,
    }
