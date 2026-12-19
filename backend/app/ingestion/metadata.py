"""Document metadata model and helpers."""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

PROCESSED, EMPTY, FAILED = "processed", "empty", "failed"


def new_document_id() -> str:
    return f"doc_{uuid.uuid4().hex[:12]}"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DocumentRecord:
    document_id: str
    filename: str
    file_hash: str
    file_type: str
    file_size_bytes: int
    uploaded_at: str
    status: str
    page_count: int = 0
    char_count: int = 0
    error_message: str | None = None
    source: str = "upload"
    page_number_source: str | None = None
    extraction_time_ms: float | None = None
    warnings: list[str] = field(default_factory=list)
    stored_path: str | None = None  # relative to the upload dir

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row) -> "DocumentRecord":
        d = dict(row)
        d["warnings"] = json.loads(d.get("warnings") or "[]")
        return cls(**d)
