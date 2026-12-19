from backend.app.ingestion.cleaner import clean_text


def test_collapses_whitespace_and_keeps_paragraphs():
    assert clean_text("a   b\t\tc \n\n\n\n d  ") == "a b c\n\nd"


def test_dehyphenates_line_breaks_only_before_lowercase():
    assert clean_text("exam-\nple") == "example"
    assert clean_text("well-\nKnown") == "well-\nKnown"


def test_removes_control_chars_and_normalises_unicode():
    assert clean_text("a\x00b\x07c") == "abc"
    assert clean_text("o\ufb03ce") == "office"  # ligature
    assert clean_text("a\xa0b") == "a b"


def test_crlf_and_idempotent():
    once = clean_text("a\r\nb\r\n\r\n\r\nc")
    assert once == "a\nb\n\nc"
    assert clean_text(once) == once
