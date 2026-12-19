import pytest

from backend.app.database.repository import StoredPage
from backend.app.ingestion.chunker import chunk_pages


def _words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_overlap_and_window_size():
    chunks = chunk_pages("doc_x", [StoredPage(1, _words(25))], chunk_size=10, overlap=3)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 10, 4]
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]  # overlap verified


def test_pages_preserved_and_never_crossed():
    pages = [StoredPage(1, _words(5, "a")), StoredPage(2, ""), StoredPage(3, _words(5, "b"))]
    chunks = chunk_pages("doc_x", pages, 10, 2)
    assert [c.page_number for c in chunks] == [1, 3]
    assert all(("a" in c.text) != ("b" in c.text) for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1] and chunks[0].chunk_id == "doc_x_c0000"


def test_exact_fit_and_invalid_overlap():
    assert len(chunk_pages("d", [StoredPage(1, _words(10))], 10, 3)) == 1
    with pytest.raises(ValueError):
        chunk_pages("d", [StoredPage(1, "x")], 10, 10)
