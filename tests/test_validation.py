import io
import zipfile

import pytest

from backend.app.ingestion.errors import ValidationError
from backend.app.ingestion.validation import sanitize_filename, validate_upload
from tests.helpers import make_docx, make_pdf

MB = 1024 * 1024
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_accepts_valid_files():
    assert validate_upload("a.pdf", make_pdf(["hi"]), "application/pdf", MB).file_type == "pdf"
    assert validate_upload("a.docx", make_docx([["hi"]]), DOCX_MIME, MB).file_type == "docx"
    assert validate_upload("a.TXT", b"hello", "text/plain", MB).file_type == "txt"


def test_generic_mime_is_accepted_when_content_is_valid():
    assert validate_upload("a.txt", b"hello", "application/octet-stream", MB).file_type == "txt"
    assert validate_upload("a.txt", b"hello", None, MB).file_type == "txt"


def test_rejects_unsupported_extension():
    for name in ("virus.exe", "noextension", "notes.md"):
        with pytest.raises(ValidationError, match="Unsupported"):
            validate_upload(name, b"x", None, MB)


def test_rejects_mime_mismatch():
    with pytest.raises(ValidationError, match="MIME"):
        validate_upload("a.pdf", make_pdf(["hi"]), "text/plain", MB)


def test_rejects_empty_and_oversized():
    with pytest.raises(ValidationError, match="empty"):
        validate_upload("a.txt", b"", None, MB)
    with pytest.raises(ValidationError, match="limit"):
        validate_upload("a.txt", b"x" * 2000, None, 1000)


def test_rejects_content_that_does_not_match_extension():
    with pytest.raises(ValidationError, match="PDF"):
        validate_upload("fake.pdf", b"just text", None, MB)
    with pytest.raises(ValidationError, match="DOCX"):
        validate_upload("fake.docx", b"just text", None, MB)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("other.txt", "x")
    with pytest.raises(ValidationError, match="DOCX"):
        validate_upload("zip.docx", buf.getvalue(), None, MB)
    with pytest.raises(ValidationError, match="binary"):
        validate_upload("bin.txt", b"abc\x00def", None, MB)


def test_filename_is_sanitized():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("C:\\dir\\file.pdf") == "file.pdf"
    with pytest.raises(ValidationError):
        sanitize_filename("")
