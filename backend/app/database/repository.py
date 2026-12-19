"""Persistence for documents, chunks, index info and the knowledge graph."""
from __future__ import annotations

import json
from dataclasses import dataclass

from backend.app.ingestion.chunker import Chunk
from backend.app.ingestion.metadata import PROCESSED, DocumentRecord

from .session import connect


@dataclass
class StoredPage:
    page_number: int
    text: str


class DocumentRepository:
    def __init__(self, db_path: str):
        self.db_path = db_path

    # ---- documents ----
    def add(self, record: DocumentRecord, pages: list) -> None:
        d = record.to_dict()
        d["warnings"] = json.dumps(d["warnings"])
        cols = ", ".join(d)
        marks = ", ".join(f":{k}" for k in d)
        with connect(self.db_path) as conn:
            conn.execute(f"INSERT INTO documents ({cols}) VALUES ({marks})", d)
            conn.executemany(
                "INSERT INTO document_pages (document_id, page_number, text, char_count) VALUES (?,?,?,?)",
                [(record.document_id, p.page_number, p.text, len(p.text)) for p in pages],
            )

    def get(self, document_id: str) -> DocumentRecord | None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        return DocumentRecord.from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC, document_id").fetchall()
        return [DocumentRecord.from_row(r) for r in rows]

    def find_processed_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status = ? LIMIT 1", (file_hash, PROCESSED)
            ).fetchone()
        return DocumentRecord.from_row(row) if row else None

    def get_pages(self, document_id: str) -> list[StoredPage]:
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT page_number, text FROM document_pages WHERE document_id = ? ORDER BY page_number",
                (document_id,),
            ).fetchall()
        return [StoredPage(r["page_number"], r["text"]) for r in rows]

    def delete(self, document_id: str) -> bool:
        with connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return cur.rowcount > 0

    # ---- chunks / index ----
    def replace_chunks(self, document_id: str, chunks: list[Chunk]) -> None:
        with connect(self.db_path) as conn:
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                "INSERT INTO document_chunks (chunk_id, document_id, chunk_index, page_number, content) VALUES (?,?,?,?,?)",
                [(c.chunk_id, c.document_id, c.chunk_index, c.page_number, c.text) for c in chunks],
            )

    def get_chunks(self, document_ids: list[str] | None = None) -> list[Chunk]:
        sql = "SELECT * FROM document_chunks"
        params: list = []
        if document_ids is not None:
            if not document_ids:
                return []
            sql += f" WHERE document_id IN ({','.join('?' * len(document_ids))})"
            params = list(document_ids)
        with connect(self.db_path) as conn:
            rows = conn.execute(sql + " ORDER BY document_id, chunk_index", params).fetchall()
        return [Chunk(r["chunk_id"], r["document_id"], r["chunk_index"], r["page_number"], r["content"]) for r in rows]

    def set_index_info(self, info: dict) -> None:
        cols = ", ".join(info)
        marks = ", ".join(f":{k}" for k in info)
        with connect(self.db_path) as conn:
            conn.execute(f"INSERT OR REPLACE INTO document_index ({cols}) VALUES ({marks})", info)

    def get_index_info(self, document_id: str) -> dict | None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM document_index WHERE document_id = ?", (document_id,)).fetchone()
        return dict(row) if row else None

    # ---- knowledge graph ----
    def replace_triples(self, document_id: str, rows: list[tuple[str, str, str, str]], status: dict) -> None:
        """rows: (chunk_id, subject, relation, object). Stored with the build status atomically."""
        with connect(self.db_path) as conn:
            conn.execute("DELETE FROM graph_triples WHERE document_id = ?", (document_id,))
            conn.executemany(
                "INSERT INTO graph_triples (document_id, chunk_id, subject, relation, object) VALUES (?,?,?,?,?)",
                [(document_id, *r) for r in rows],
            )
            conn.execute(
                "INSERT OR REPLACE INTO graph_status (document_id, chunks_processed, chunks_total, triples_kept, "
                "triples_rejected, build_time_ms, built_at) VALUES (:document_id, :chunks_processed, :chunks_total, "
                ":triples_kept, :triples_rejected, :build_time_ms, :built_at)",
                {"document_id": document_id, **status},
            )

    def get_triples(self, document_ids: list[str]) -> list[dict]:
        if not document_ids:
            return []
        with connect(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT chunk_id, subject, relation, object FROM graph_triples WHERE document_id IN "
                f"({','.join('?' * len(document_ids))}) ORDER BY id", list(document_ids)).fetchall()
        return [dict(r) for r in rows]

    def get_graph_status(self, document_id: str) -> dict | None:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM graph_status WHERE document_id = ?", (document_id,)).fetchone()
        return dict(row) if row else None
