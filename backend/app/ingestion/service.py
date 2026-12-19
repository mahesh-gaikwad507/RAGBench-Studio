"""Ingestion orchestration: validate -> dedupe -> parse -> clean -> persist."""
from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from backend.app.database.repository import DocumentRepository, StoredPage

from .cleaner import clean_text
from .errors import UnreadableDocument, ValidationError
from .metadata import EMPTY, FAILED, PROCESSED, DocumentRecord, new_document_id, sha256_hex, utc_now_iso
from .parser import parse_document
from .validation import sanitize_filename, validate_upload

log = logging.getLogger(__name__)
_DOC_ID = re.compile(r"^doc_[0-9a-f]{12}$")


@dataclass
class IngestResult:
    filename: str
    outcome: str  # processed | duplicate | empty | failed | rejected
    message: str
    document_id: str | None = None


def ingest_upload(filename: str, data: bytes, mime: str | None, *, repo: DocumentRepository,
                  upload_dir: str | Path, max_upload_mb: int) -> IngestResult:
    try:
        display = sanitize_filename(filename)
    except ValidationError:
        display = "(unnamed)"

    try:
        v = validate_upload(filename, data, mime, max_upload_mb * 1024 * 1024)
    except ValidationError as exc:
        return IngestResult(display, "rejected", str(exc))

    file_hash = sha256_hex(data)
    dup = repo.find_processed_by_hash(file_hash)
    if dup:
        return IngestResult(display, "duplicate", f"Identical file already uploaded as '{dup.filename}' ({dup.document_id}).", dup.document_id)

    doc_id = new_document_id()
    base = dict(document_id=doc_id, filename=v.original_filename, file_hash=file_hash, file_type=v.file_type,
                file_size_bytes=v.size_bytes, uploaded_at=utc_now_iso())

    try:
        parsed = parse_document(v.file_type, data)
    except UnreadableDocument as exc:
        repo.add(DocumentRecord(**base, status=FAILED, error_message=str(exc)), [])
        log.info("ingest failed doc_id=%s type=%s", doc_id, v.file_type)
        return IngestResult(display, "failed", str(exc), doc_id)

    pages = [StoredPage(p.page_number, clean_text(p.text)) for p in parsed.pages]
    char_count = sum(len(p.text) for p in pages)
    warnings = list(parsed.warnings)
    blank = [p.page_number for p in pages if not p.text]

    common = dict(page_count=len(pages), page_number_source=parsed.page_number_source,
                  extraction_time_ms=parsed.extraction_time_ms)

    if char_count == 0:
        hint = " It may be scanned or image-only (OCR is not supported yet)." if v.file_type == "pdf" else ""
        msg = f"No extractable text found.{hint}"
        repo.add(DocumentRecord(**base, **common, status=EMPTY, error_message=msg, warnings=warnings), pages)
        return IngestResult(display, "empty", msg, doc_id)

    if blank:
        shown = ", ".join(map(str, blank[:20])) + (" ..." if len(blank) > 20 else "")
        warnings.append(f"{len(blank)} page(s) without extractable text: {shown}")

    rel = f"{doc_id}/{doc_id}.{v.file_type}"  # storage path never uses the user-supplied name
    target = Path(upload_dir) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    record = DocumentRecord(**base, **common, status=PROCESSED, char_count=char_count, warnings=warnings, stored_path=rel)
    try:
        repo.add(record, pages)
    except Exception:
        shutil.rmtree(target.parent, ignore_errors=True)
        raise
    log.info("ingested doc_id=%s type=%s pages=%d", doc_id, v.file_type, len(pages))
    return IngestResult(display, "processed", f"Extracted {len(pages)} page(s), {char_count:,} characters.", doc_id)


def delete_document(document_id: str, *, repo: DocumentRepository, upload_dir: str | Path, store=None) -> bool:
    if not _DOC_ID.match(document_id):
        return False
    if store is not None:
        store.delete_document(document_id)
    deleted = repo.delete(document_id)
    shutil.rmtree(Path(upload_dir) / document_id, ignore_errors=True)
    return deleted
