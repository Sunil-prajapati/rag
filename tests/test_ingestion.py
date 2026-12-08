"""Reading and chunking. Uses the real tokenizer."""

import pytest

from app.chunker import chunk_text, count_tokens
from app.loader import clean_pdf_text

TEXT = " ".join(f"word{i} retrieval" for i in range(400))


def test_chunks_respect_the_size_limit():
    chunks = chunk_text(TEXT, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(sum(count_tokens(c.split())) <= 100 for c in chunks)


def test_no_word_is_lost_or_cut():
    chunks = chunk_text(TEXT, size=100, overlap=0)
    assert " ".join(chunks).split() == TEXT.split()


def test_overlap_repeats_the_end_of_the_previous_chunk():
    first, second = chunk_text(TEXT, size=100, overlap=20)[:2]
    assert second.split()[0] in first.split()


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n ") == []


@pytest.mark.parametrize("overlap", [-1, 100, 200])
def test_bad_overlap_is_refused(overlap):
    with pytest.raises(ValueError):
        chunk_text(TEXT, size=100, overlap=overlap)


def test_pdf_cleaning_rejoins_split_words():
    assert clean_pdf_text("retrie-\nval  is\nfun\x00") == "retrieval is fun"
