import pytest

from backend.app.ingestion.errors import UnreadableDocument
from backend.app.ingestion.parser import parse_document
from tests.helpers import make_blank_pdf, make_docx, make_encrypted_pdf, make_pdf


def test_pdf_pages_and_numbers_preserved():
    parsed = parse_document("pdf", make_pdf(["Minimum CGPA is 7.0", "Second page text", "Third page text"]))
    assert [p.page_number for p in parsed.pages] == [1, 2, 3]
    assert "Minimum CGPA is 7.0" in parsed.pages[0].text
    assert "Third page" in parsed.pages[2].text
    assert parsed.page_number_source == "native"
    assert parsed.extraction_time_ms >= 0


def test_blank_pdf_yields_empty_pages_not_error():
    parsed = parse_document("pdf", make_blank_pdf(2))
    assert len(parsed.pages) == 2 and all(not p.text.strip() for p in parsed.pages)


def test_corrupt_and_encrypted_pdf_are_unreadable():
    with pytest.raises(UnreadableDocument):
        parse_document("pdf", b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(UnreadableDocument, match="password"):
        parse_document("pdf", make_encrypted_pdf())


def test_docx_page_breaks_and_tables():
    data = make_docx([["Intro paragraph"], ["Page two text"]], table=[["Name", "CGPA"], ["Asha", "8.1"]])
    parsed = parse_document("docx", data)
    assert len(parsed.pages) == 2
    assert "Intro paragraph" in parsed.pages[0].text
    assert "Page two text" in parsed.pages[1].text
    assert "Asha | 8.1" in parsed.pages[1].text  # table sits after the break
    assert parsed.page_number_source == "explicit_page_breaks"


def test_corrupt_docx_is_unreadable():
    with pytest.raises(UnreadableDocument):
        parse_document("docx", b"PK\x03\x04 broken")


def test_txt_utf8_form_feed_and_fallback_encoding():
    assert parse_document("txt", "héllo".encode("utf-8")).pages[0].text == "héllo"
    ff = parse_document("txt", b"page one\fpage two")
    assert [p.page_number for p in ff.pages] == [1, 2] and ff.page_number_source == "form_feed"
    legacy = parse_document("txt", "caf\xe9".encode("cp1252"))
    assert legacy.pages[0].text == "café" and legacy.warnings
