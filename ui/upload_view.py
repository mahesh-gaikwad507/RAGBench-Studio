"""Document Vault panel: upload PDFs, index them for retrieval, select active sources, and manage files."""
from __future__ import annotations

import html

import streamlit as st

from backend.app.indexing import index_document
from backend.app.ingestion.service import delete_document, ingest_upload
from ui import theme
from ui.state import get_embedder, get_repo, get_store

OUTCOME_ICON = {"processed": "✅", "duplicate": "ℹ️", "empty": "⚠️", "failed": "❌", "rejected": "❌"}


def ready_documents(settings):
    repo = get_repo(settings.db_path)
    return [d for d in repo.list_documents() if d.status == "processed" and repo.get_index_info(d.document_id)]


def total_indexed_chunks(settings) -> int:
    repo = get_repo(settings.db_path)
    total = 0
    for d in repo.list_documents():
        if d.status == "processed":
            info = repo.get_index_info(d.document_id)
            if info:
                total += int(info.get("chunk_count", 0))
    return total


def _prepare(settings, doc_id: str) -> str | None:
    """Make a document searchable. Returns an error message, or None on success."""
    repo = get_repo(settings.db_path)
    if repo.get_index_info(doc_id):
        return None
    try:
        index_document(
            doc_id,
            repo=repo,
            embedder=get_embedder(settings.embedding_model),
            store=get_store(settings.chroma_dir),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            embedding_model=settings.embedding_model,
        )
        return None
    except Exception as exc:
        return (
            f"Could not prepare this PDF for retrieval ({type(exc).__name__}). "
            "On the very first run an internet connection is needed once to download the embedding model."
        )


def _clear_stale_state(deleted_doc_id: str) -> None:
    exp = st.session_state.get("experiment")
    if exp and any(d.get("document_id") == deleted_doc_id for d in exp.get("documents", [])):
        st.session_state.pop("experiment", None)
    prev = st.session_state.get("retrieved_preview")
    if prev and deleted_doc_id in prev.get("document_ids", []):
        st.session_state.pop("retrieved_preview", None)


def render_vault(settings) -> list[str]:
    """Render the PDF upload & library vault on the front page. Returns selected ready document IDs."""
    repo = get_repo(settings.db_path)
    st.session_state.setdefault("upload_nonce", 0)
    st.session_state.setdefault("selected_docs", {})

    with st.container(border=True):
        theme.section("PDF Vault", "Upload PDFs and select which files to retrieve from.")

        for kind, text in st.session_state.pop("upload_msgs", []):
            getattr(st, kind)(text)

        files = st.file_uploader(
            "Drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"up_{st.session_state['upload_nonce']}",
            label_visibility="collapsed",
        )
        if st.button("Upload & Index PDFs", type="primary", disabled=not files, width="stretch"):
            msgs = []
            for f in files:
                with st.spinner(f"Reading {f.name}..."):
                    r = ingest_upload(
                        f.name,
                        f.getvalue(),
                        f.type,
                        repo=repo,
                        upload_dir=settings.upload_dir,
                        max_upload_mb=settings.max_upload_mb,
                    )
                if r.outcome in ("processed", "duplicate") and r.document_id:
                    with st.spinner(f"Indexing {f.name}..."):
                        err = _prepare(settings, r.document_id)
                    if err:
                        msgs.append(("error", f"❌ **{r.filename}**: {err}"))
                    else:
                        st.session_state["selected_docs"][r.document_id] = True
                        note = "indexed and ready." if r.outcome == "processed" else "already uploaded and ready."
                        msgs.append(("success", f"✅ **{r.filename}** {note}"))
                else:
                    kind = "warning" if r.outcome == "empty" else "error"
                    msgs.append((kind, f"{OUTCOME_ICON[r.outcome]} **{r.filename}**: {r.message}"))
            st.session_state["upload_msgs"] = msgs
            st.session_state["upload_nonce"] += 1
            st.rerun()

        docs = repo.list_documents()
        selected_ids: list[str] = []

        if not docs:
            st.caption("No PDFs uploaded yet. Upload a PDF above to start retrieving answers.")
            return []

        st.markdown("---")
        st.caption(f"Uploaded Library ({len(docs)})")

        for d in docs:
            idx_info = repo.get_index_info(d.document_id) if d.status == "processed" else None
            ready = d.status == "processed" and idx_info is not None
            safe_name = html.escape(d.filename)
            chunks_lbl = f" · {idx_info['chunk_count']} chunks" if idx_info else ""

            row_cols = st.columns([0.9, 5.1, 1.5])
            with row_cols[0]:
                if ready:
                    default_sel = st.session_state["selected_docs"].get(d.document_id, True)
                    checked = st.checkbox(
                        "Use",
                        value=default_sel,
                        key=f"sel_{d.document_id}",
                        label_visibility="collapsed",
                        help="Include this PDF in retrieval",
                    )
                    st.session_state["selected_docs"][d.document_id] = checked
                    if checked:
                        selected_ids.append(d.document_id)
                else:
                    st.markdown("⏳" if d.status == "processed" else "⚠️")

            with row_cols[1]:
                badge = (
                    theme.chip("Ready", "good")
                    if ready
                    else (theme.chip("Needs index", "mid") if d.status == "processed" else theme.chip(d.status.title(), "low"))
                )
                st.markdown(
                    f'<div class="doc-name">{safe_name} {badge}</div>'
                    f'<div class="doc-sub">{d.page_count} page(s){chunks_lbl}</div>',
                    unsafe_allow_html=True,
                )

            with row_cols[2]:
                if st.button("✕", key=f"rm_{d.document_id}", help=f"Remove {d.filename}", width="stretch"):
                    delete_document(
                        d.document_id,
                        repo=repo,
                        upload_dir=settings.upload_dir,
                        store=get_store(settings.chroma_dir),
                    )
                    st.session_state["selected_docs"].pop(d.document_id, None)
                    _clear_stale_state(d.document_id)
                    st.rerun()

            if d.status == "processed" and not ready:
                if st.button(f"Prepare {d.filename}", key=f"retry_{d.document_id}", width="stretch"):
                    with st.spinner(f"Indexing {d.filename}..."):
                        err = _prepare(settings, d.document_id)
                    if err:
                        st.session_state["upload_msgs"] = [("error", err)]
                    else:
                        st.session_state["selected_docs"][d.document_id] = True
                        st.session_state["upload_msgs"] = [("success", f"✅ **{d.filename}** is indexed and ready.")]
                    st.rerun()
            elif d.error_message:
                st.caption(d.error_message)

    return selected_ids
