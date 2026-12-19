"""SQLite connection and schema management."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id        TEXT PRIMARY KEY,
    filename           TEXT NOT NULL,
    file_hash          TEXT NOT NULL,
    file_type          TEXT NOT NULL,
    file_size_bytes    INTEGER NOT NULL,
    page_count         INTEGER NOT NULL DEFAULT 0,
    char_count         INTEGER NOT NULL DEFAULT 0,
    uploaded_at        TEXT NOT NULL,
    status             TEXT NOT NULL,
    error_message      TEXT,
    source             TEXT NOT NULL DEFAULT 'upload',
    page_number_source TEXT,
    extraction_time_ms REAL,
    warnings           TEXT NOT NULL DEFAULT '[]',
    stored_path        TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);

CREATE TABLE IF NOT EXISTS document_pages (
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    char_count  INTEGER NOT NULL,
    PRIMARY KEY (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id     TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,
    page_number  INTEGER NOT NULL,
    content      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(document_id);

CREATE TABLE IF NOT EXISTS document_index (
    document_id     TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
    chunk_count     INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim   INTEGER NOT NULL,
    chunk_size      INTEGER NOT NULL,
    chunk_overlap   INTEGER NOT NULL,
    chunking_ms     REAL NOT NULL,
    embedding_ms    REAL NOT NULL,
    indexing_ms     REAL NOT NULL,
    indexed_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_triples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    chunk_id    TEXT NOT NULL,
    subject     TEXT NOT NULL,
    relation    TEXT NOT NULL,
    object      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_triples_doc ON graph_triples(document_id);

CREATE TABLE IF NOT EXISTS graph_status (
    document_id      TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
    chunks_processed INTEGER NOT NULL,
    chunks_total     INTEGER NOT NULL,
    triples_kept     INTEGER NOT NULL,
    triples_rejected INTEGER NOT NULL,
    build_time_ms    REAL NOT NULL,
    built_at         TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: str | Path):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
