"""Upload validation: extension, declared MIME, size, and content sniffing.

The browser-declared MIME type is never trusted on its own; file contents are checked too.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from .errors import ValidationError

ALLOWED_MIME = {
    "pdf": {"application/pdf"},
    "txt": {"text/plain"},
    "docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
}
GENERIC_MIME = {"", "application/octet-stream"}
MAX_DOCX_UNCOMPRESSED = 200 * 1024 * 1024  # zip-bomb guard


@dataclass(frozen=True)
class ValidatedUpload:
    original_filename: str
    file_type: str
    size_bytes: int


def sanitize_filename(name: str) -> str:
    """Strip directory parts and control characters. Never used to build storage paths."""
    base = PurePosixPath((name or "").replace("\\", "/")).name
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    if not base:
        raise ValidationError("Missing filename.")
    return base[:255]


def validate_upload(filename: str, data: bytes, mime: str | None, max_bytes: int) -> ValidatedUpload:
    name = sanitize_filename(filename)
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_MIME:
        raise ValidationError(f"Unsupported file type '.{ext}'. Allowed: PDF, DOCX, TXT.")

    declared = (mime or "").split(";")[0].strip().lower()
    if declared not in GENERIC_MIME and declared not in ALLOWED_MIME[ext]:
        raise ValidationError(f"MIME type '{declared}' does not match a .{ext} file.")

    if len(data) == 0:
        raise ValidationError("File is empty (0 bytes).")
    if len(data) > max_bytes:
        raise ValidationError(f"File is {len(data) / 1024 / 1024:.1f} MB; the limit is {max_bytes / 1024 / 1024:.0f} MB.")

    _sniff(ext, data)
    return ValidatedUpload(original_filename=name, file_type=ext, size_bytes=len(data))


def _sniff(ext: str, data: bytes) -> None:
    if ext == "pdf":
        if b"%PDF-" not in data[:1024]:
            raise ValidationError("File content is not a valid PDF.")
    elif ext == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if "word/document.xml" not in names:
                    raise ValidationError("File content is not a valid DOCX document.")
                if sum(i.file_size for i in zf.infolist()) > MAX_DOCX_UNCOMPRESSED:
                    raise ValidationError("DOCX expands to an unreasonable size; rejected.")
        except zipfile.BadZipFile as exc:
            raise ValidationError("File content is not a valid DOCX document.") from exc
    elif ext == "txt":
        if b"\x00" in data:
            raise ValidationError("File contains binary data and is not a plain text file.")
