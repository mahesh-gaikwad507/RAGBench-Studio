from backend.app.database.repository import DocumentRepository, StoredPage
from backend.app.database.session import connect, init_db
from backend.app.ingestion.metadata import FAILED, PROCESSED, DocumentRecord


def _repo(tmp_path):
    db = str(tmp_path / "t.sqlite")
    init_db(db)
    return DocumentRepository(db), db


def _rec(doc_id="doc_aaaaaaaaaaaa", h="h1", status=PROCESSED):
    return DocumentRecord(document_id=doc_id, filename="a.pdf", file_hash=h, file_type="pdf",
                          file_size_bytes=10, uploaded_at="2026-01-01T00:00:00+00:00", status=status,
                          page_count=2, warnings=["w1"])


def test_add_get_list_roundtrip(tmp_path):
    repo, _ = _repo(tmp_path)
    repo.add(_rec(), [StoredPage(1, "one"), StoredPage(2, "two")])
    got = repo.get("doc_aaaaaaaaaaaa")
    assert got.filename == "a.pdf" and got.warnings == ["w1"]
    assert [(p.page_number, p.text) for p in repo.get_pages("doc_aaaaaaaaaaaa")] == [(1, "one"), (2, "two")]
    assert len(repo.list_documents()) == 1


def test_hash_lookup_ignores_failed_records(tmp_path):
    repo, _ = _repo(tmp_path)
    repo.add(_rec("doc_bbbbbbbbbbbb", "hx", FAILED), [])
    assert repo.find_processed_by_hash("hx") is None
    repo.add(_rec("doc_cccccccccccc", "hx", PROCESSED), [])
    assert repo.find_processed_by_hash("hx").document_id == "doc_cccccccccccc"


def test_delete_cascades_to_pages(tmp_path):
    repo, db = _repo(tmp_path)
    repo.add(_rec(), [StoredPage(1, "one")])
    assert repo.delete("doc_aaaaaaaaaaaa") is True
    assert repo.delete("doc_aaaaaaaaaaaa") is False
    with connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM document_pages").fetchone()[0] == 0
