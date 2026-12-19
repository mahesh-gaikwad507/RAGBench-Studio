from backend.app.database.repository import DocumentRepository
from backend.app.database.session import init_db
from backend.app.ingestion.service import delete_document, ingest_upload
from tests.helpers import make_blank_pdf, make_docx, make_pdf


def _env(tmp_path):
    db = str(tmp_path / "t.sqlite")
    init_db(db)
    return dict(repo=DocumentRepository(db), upload_dir=tmp_path / "uploads", max_upload_mb=5)


def test_pdf_end_to_end_preserves_pages_and_metadata(tmp_path):
    env = _env(tmp_path)
    r = ingest_upload("placement_policy.pdf", make_pdf(["Page one CGPA 7.0", "Page two rules"]), "application/pdf", **env)
    assert r.outcome == "processed" and r.document_id.startswith("doc_")
    rec = env["repo"].get(r.document_id)
    assert (rec.filename, rec.file_type, rec.page_count, rec.status) == ("placement_policy.pdf", "pdf", 2, "processed")
    assert len(rec.file_hash) == 64 and rec.uploaded_at and rec.extraction_time_ms is not None
    pages = env["repo"].get_pages(r.document_id)
    assert [p.page_number for p in pages] == [1, 2] and "CGPA 7.0" in pages[0].text
    assert (tmp_path / "uploads" / rec.stored_path).exists()


def test_docx_and_txt_upload(tmp_path):
    env = _env(tmp_path)
    assert ingest_upload("a.docx", make_docx([["hello docx"]]), None, **env).outcome == "processed"
    assert ingest_upload("a.txt", b"hello txt", "text/plain", **env).outcome == "processed"
    assert len(env["repo"].list_documents()) == 2


def test_duplicate_upload_is_skipped(tmp_path):
    env = _env(tmp_path)
    data = make_pdf(["same content"])
    first = ingest_upload("a.pdf", data, None, **env)
    second = ingest_upload("copy.pdf", data, None, **env)
    assert second.outcome == "duplicate" and second.document_id == first.document_id
    assert len(env["repo"].list_documents()) == 1


def test_empty_document_recorded_with_status(tmp_path):
    env = _env(tmp_path)
    r = ingest_upload("blank.pdf", make_blank_pdf(2), None, **env)
    assert r.outcome == "empty" and "OCR" in r.message
    rec = env["repo"].get(r.document_id)
    assert rec.status == "empty" and rec.stored_path is None
    assert ingest_upload("ws.txt", b"   \n\n  ", None, **env).outcome == "empty"


def test_unreadable_recorded_as_failed_and_invalid_rejected_without_record(tmp_path):
    env = _env(tmp_path)
    r = ingest_upload("bad.pdf", b"%PDF-1.4 garbage", None, **env)
    assert r.outcome == "failed" and env["repo"].get(r.document_id).status == "failed"
    before = len(env["repo"].list_documents())
    assert ingest_upload("x.exe", b"MZ", None, **env).outcome == "rejected"
    assert ingest_upload("big.txt", b"x" * (6 * 1024 * 1024), None, **env).outcome == "rejected"
    assert len(env["repo"].list_documents()) == before


def test_user_filename_never_used_as_storage_path(tmp_path):
    env = _env(tmp_path)
    r = ingest_upload("../../evil.txt", b"hello", None, **env)
    rec = env["repo"].get(r.document_id)
    assert rec.filename == "evil.txt" and ".." not in rec.stored_path
    assert not (tmp_path.parent / "evil.txt").exists()


def test_delete_removes_record_pages_and_file(tmp_path):
    env = _env(tmp_path)
    r = ingest_upload("a.txt", b"hello", None, **env)
    folder = tmp_path / "uploads" / r.document_id
    assert folder.exists()
    assert delete_document(r.document_id, repo=env["repo"], upload_dir=env["upload_dir"]) is True
    assert env["repo"].get(r.document_id) is None and not folder.exists()
    assert delete_document("../../etc", repo=env["repo"], upload_dir=env["upload_dir"]) is False
