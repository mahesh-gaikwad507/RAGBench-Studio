"""Interface 1: Ask Question bar, joblib PDF history, 8 color-coded clickable RAG boxes, and Compare button."""
from __future__ import annotations

import streamlit as st

from backend.app.cache.joblib_store import pdf_fingerprint
from backend.app.config import resolve_active_backend
from backend.app.health import check_cloud_api, check_ollama
from backend.app.orchestrator.benchmark_runner import complete_benchmark, run_or_merge_method
from backend.app.rag.resources import RAGResources
from backend.app.rag.types import RAGConfig
from backend.app.registry import ARCHITECTURES
from ui import theme
from ui.method_catalog import METHOD_INSIGHTS
from ui.state import (
    get_compute_cache,
    get_embedder,
    get_history_cache,
    get_llm,
    get_repo,
    get_reranker,
    get_store,
)


def _selected_fingerprint(settings, doc_ids: list[str]) -> str:
    repo = get_repo(settings.db_path)
    hashes = []
    for d in doc_ids:
        rec = repo.get(d)
        hashes.append(rec.file_hash if rec else d)
    return pdf_fingerprint(hashes)


def _build_resources(settings, doc_ids: list[str], notify=None) -> RAGResources:
    provider, model, token = resolve_active_backend(settings)
    return RAGResources(
        get_repo(settings.db_path),
        get_embedder(settings.embedding_model),
        get_store(settings.chroma_dir),
        get_llm(settings, provider=provider, model=model, api_key=token),
        get_reranker(settings.reranker_model),
        doc_ids,
        notify=notify,
        compute_cache=get_compute_cache(settings.cache_dir),
    )


def _check_engine_ready(settings) -> bool:
    provider, model, token = resolve_active_backend(settings)
    if provider in ("groq", "gemini", "huggingface"):
        base_url = getattr(settings, f"{'hf' if provider == 'huggingface' else provider}_base_url")
        if not token:
            st.error("API token is not configured in `.env` (`LLM_API_KEY=...`).")
            return False
        status = check_cloud_api(token, base_url, timeout=3.0)
        if not status["reachable"]:
            st.error("Could not reach the configured LLM API. Check your internet connection and try again.")
            return False
        return True

    engine = check_ollama(settings.ollama_base_url, model, timeout=2.0)
    if not engine["reachable"]:
        st.error("Local Ollama isn't running. Start Ollama and try again.")
        return False
    if not engine["model_installed"]:
        st.error(f"Model `{model}` isn't installed in Ollama.")
        return False
    return True


def _merge_with_joblib_cache(settings, fingerprint: str, query: str, doc_ids: list[str], model: str) -> dict | None:
    history_cache = get_history_cache(settings.cache_dir)
    cached_by_arch = history_cache.load_cached_results(
        fingerprint, query, model=model, top_k=settings.top_k
    )
    current = st.session_state.get("experiment")
    current_matches = (
        current is not None
        and current.get("query") == query
        and [d.get("document_id") for d in current.get("documents", [])] == list(doc_ids)
        and ((current.get("settings") or {}).get("llm") or {}).get("model") in (None, model)
    )
    merged: dict[str, dict] = {}
    if cached_by_arch:
        merged.update(cached_by_arch)
    if current_matches:
        for r in current.get("results", []):
            if r.get("status") == "completed" or r["architecture"] not in merged:
                merged[r["architecture"]] = r

    if not merged:
        return current if current_matches else None

    repo = get_repo(settings.db_path)
    docs_meta = [
        {"document_id": d, "filename": repo.get(d).filename if repo.get(d) else d}
        for d in doc_ids
    ]
    ordered = [k for k in ARCHITECTURES if k in merged]
    base = dict(current) if current_matches else {}
    return {
        "experiment_id": base.get("experiment_id", f"cached_{fingerprint[:8]}"),
        "created_at": base.get("created_at", ""),
        "query": query,
        "reference_answer": None,
        "architectures": ordered,
        "documents": docs_meta,
        "settings": base.get("settings") or {
            **settings.public_dict(),
            "llm": {"model": model},
            "rag_config": {"top_k": settings.top_k},
        },
        "evaluator": base.get("evaluator", "llm-judge-v1"),
        "run_order": base.get("run_order", "sequential"),
        "results": [merged[k] for k in ordered],
    }


def _run_single_method(settings, doc_ids: list[str], fingerprint: str, query: str, arch_key: str) -> bool:
    cls = ARCHITECTURES[arch_key]
    _, model, _ = resolve_active_backend(settings)
    history_cache = get_history_cache(settings.cache_dir)
    seed_exp = _merge_with_joblib_cache(settings, fingerprint, query, doc_ids, model)
    if seed_exp:
        existing = {r["architecture"]: r for r in seed_exp.get("results", [])}
        if arch_key in existing and existing[arch_key].get("status") == "completed":
            st.session_state["experiment"] = seed_exp
            st.session_state["selected_method"] = arch_key
            st.session_state["cache_hit_msg"] = f"⚡ Loaded **{cls.name}** from saved PDF history (joblib)."
            return True

    status = st.status(f"Running {cls.name}...", expanded=True)

    def progress(event, *args):
        if event == "start":
            status.update(label=f"Running {args[0]}...")
        elif event == "done":
            name, r = args
            status.write(f"{'✅' if r.status == 'completed' else '⚠️'} {name} · {r.metrics['total_time_ms'] / 1000:.1f}s")
        elif event == "evaluating":
            status.update(label=args[0] if args else "Evaluating accuracy...")

    try:
        res = _build_resources(settings, doc_ids, notify=lambda m: status.write(m))
        cfg = RAGConfig(top_k=settings.top_k, graph_max_chunks=settings.graph_max_chunks)
        snapshot = {**settings.public_dict(), "llm": res.llm.get_model_info(), "rag_config": cfg.__dict__}
        exp = run_or_merge_method(
            seed_exp,
            query,
            arch_key,
            res,
            cfg,
            settings_snapshot=snapshot,
            reference=None,
            progress=progress,
            experiments_dir=settings.experiments_dir,
        )
    except Exception as exc:
        status.update(label="Run failed", state="error")
        st.error(f"Could not complete {cls.name} ({type(exc).__name__}). Please try again.")
        return False

    history_cache.save_experiment(fingerprint, exp, model=model, top_k=settings.top_k)
    st.session_state["experiment"] = exp
    st.session_state["selected_method"] = arch_key
    status.update(label=f"{cls.name} complete", state="complete", expanded=False)
    return True


def _run_compare_all(settings, doc_ids: list[str], fingerprint: str, query: str) -> bool:
    _, model, _ = resolve_active_backend(settings)
    history_cache = get_history_cache(settings.cache_dir)
    seed_exp = _merge_with_joblib_cache(settings, fingerprint, query, doc_ids, model)
    if seed_exp:
        completed_keys = {r["architecture"] for r in seed_exp.get("results", []) if r.get("status") == "completed"}
        if completed_keys == set(ARCHITECTURES):
            st.session_state["experiment"] = seed_exp
            st.session_state["cache_hit_msg"] = "⚡ Loaded all 8 methods from saved PDF history (joblib)."
            return True

    if not _check_engine_ready(settings):
        return False

    status = st.status("Comparing all 8 RAG methods...", expanded=True)

    def progress(event, *args):
        if event == "start":
            status.update(label=f"Running {args[0]}...")
        elif event == "done":
            name, r = args
            ret_s = r.metrics.get("retrieval_time_ms", 0.0) / 1000.0
            tot_s = r.metrics.get("total_time_ms", 0.0) / 1000.0
            status.write(f"{'✅' if r.status == 'completed' else '⚠️'} {name} · retrieve {ret_s:.2f}s · total {tot_s:.1f}s")
        elif event == "evaluating":
            status.update(label=args[0] if args else "Evaluating accuracy...")

    try:
        res = _build_resources(settings, doc_ids, notify=lambda m: status.write(m))
        cfg = RAGConfig(top_k=settings.top_k, graph_max_chunks=settings.graph_max_chunks)
        snapshot = {**settings.public_dict(), "llm": res.llm.get_model_info(), "rag_config": cfg.__dict__}
        exp = complete_benchmark(
            seed_exp,
            query,
            list(ARCHITECTURES),
            res,
            cfg,
            settings_snapshot=snapshot,
            reference=None,
            progress=progress,
            experiments_dir=settings.experiments_dir,
        )
    except Exception as exc:
        status.update(label="Comparison failed", state="error")
        st.error(f"Could not complete the comparison ({type(exc).__name__}). Please try again.")
        return False

    history_cache.save_experiment(fingerprint, exp, model=model, top_k=settings.top_k)
    st.session_state["experiment"] = exp
    status.update(label="All 8 methods compared", state="complete", expanded=False)
    return True


def _method_box_label(key: str, res_item: dict | None, is_selected: bool) -> str:
    cls = ARCHITECTURES[key]
    meta = METHOD_INSIGHTS.get(key, {})
    badge = meta.get("badge", "RAG")
    if res_item:
        if res_item.get("status") != "completed":
            status_line = "Failed · click to view"
        else:
            ev = res_item.get("evaluation") or {}
            pct = ev.get("accuracy_pct")
            pct_txt = f"{pct}%" if pct is not None else "n/a"
            ret_ms = (res_item.get("metrics") or {}).get("retrieval_time_ms", 0.0)
            ret_txt = f"{ret_ms:.0f}ms" if ret_ms < 1000 else f"{ret_ms / 1000:.1f}s"
            prefix = "✓ Viewing · " if is_selected else ""
            status_line = f"{prefix}Acc {pct_txt} · Ret {ret_txt}"
    else:
        status_line = badge
    return f"**{cls.name}**  \n{status_line}"


def render_front_workbench(settings, selected_doc_ids: list[str]) -> None:
    if "pending_query" in st.session_state:
        q_val = st.session_state.pop("pending_query")
        st.session_state["saved_query"] = q_val
        st.session_state["query_input"] = q_val
    st.session_state.setdefault("selected_method", "naive")
    st.session_state.setdefault("saved_query", "")

    _, active_model, _ = resolve_active_backend(settings)
    fingerprint = _selected_fingerprint(settings, selected_doc_ids) if selected_doc_ids else ""
    history_cache = get_history_cache(settings.cache_dir)

    with st.container(border=True):
        theme.section(
            "Ask a Question & Choose a RAG Method",
            "Type your question, click any color-coded RAG box for its individual answer, or click Compare for all methods.",
        )

        notice = st.session_state.pop("workbench_notice", None)
        if notice:
            st.info(notice)
        cache_msg = st.session_state.pop("cache_hit_msg", None)
        if cache_msg:
            st.success(cache_msg)

        q_col, cmp_col = st.columns([3.0, 1.15], gap="small")
        with q_col:
            query = st.text_input(
                "Ask your question",
                value=st.session_state["saved_query"],
                placeholder="Ask a question about your uploaded PDF...",
                key="query_input",
                label_visibility="collapsed",
            )
            st.session_state["saved_query"] = query

        clean_query = query.strip()
        can_query = bool(clean_query and selected_doc_ids)

        with cmp_col:
            compare_clicked = st.button(
                "Compare All 8 →",
                type="primary",
                key="compare_all_btn",
                disabled=not can_query,
                width="stretch",
                help="Run all 8 RAG methods (reusing saved PDF history) and open Interface 2",
            )

        saved_entries = history_cache.list_history(fingerprint) if fingerprint else []
        if saved_entries:
            h1, h2, h3 = st.columns([3.2, 1.0, 0.85], gap="small")
            labels = {
                i: f"{e['query']} ({len(e.get('results_by_arch') or {})}/8 cached)"
                for i, e in enumerate(saved_entries)
            }
            with h1:
                pick = st.selectbox(
                    "Saved history for this PDF",
                    list(labels),
                    format_func=labels.get,
                    key=f"hist_pick_{fingerprint}",
                    label_visibility="collapsed",
                )
            with h2:
                if st.button("Load History", key="load_hist_btn", width="stretch"):
                    chosen_entry = saved_entries[pick]
                    st.session_state["pending_query"] = chosen_entry["query"]
                    st.session_state["experiment"] = _merge_with_joblib_cache(
                        settings, fingerprint, chosen_entry["query"], selected_doc_ids, active_model
                    )
                    res_list = (st.session_state.get("experiment") or {}).get("results") or []
                    if res_list:
                        st.session_state["selected_method"] = res_list[0]["architecture"]
                    st.session_state["cache_hit_msg"] = "⚡ Loaded saved answers & accuracy from PDF history (joblib)."
                    st.rerun()
            with h3:
                if st.button("Clear", key="clear_hist_btn", width="stretch", help="Clear saved joblib history for this PDF"):
                    history_cache.clear_pdf(fingerprint)
                    st.rerun()

        if not selected_doc_ids:
            st.caption("Upload and select at least one ready PDF on the left to enable questions and RAG methods.")
        elif not clean_query:
            st.caption("Enter a question above, then click any RAG method box below or click Compare All 8.")

        merged_exp = (
            _merge_with_joblib_cache(settings, fingerprint, clean_query, selected_doc_ids, active_model)
            if can_query
            else None
        )
        if merged_exp:
            st.session_state["experiment"] = merged_exp
        run_results = {r["architecture"]: r for r in (merged_exp or {}).get("results", [])}

        if compare_clicked:
            if _run_compare_all(settings, selected_doc_ids, fingerprint, clean_query):
                st.session_state["active_interface"] = "compare"
                st.rerun()

        st.markdown('<div class="insight-kicker" style="margin-top:0.55rem;margin-bottom:0.35rem;">Clickable RAG Methods</div>', unsafe_allow_html=True)

        with st.container(key="rag_method_grid"):
            arch_keys = list(ARCHITECTURES)
            for row_start in range(0, len(arch_keys), 4):
                cols = st.columns(4, gap="small")
                for col, key in zip(cols, arch_keys[row_start : row_start + 4]):
                    res_item = run_results.get(key)
                    is_selected = bool(res_item and st.session_state.get("selected_method") == key)
                    with col:
                        if st.button(
                            _method_box_label(key, res_item, is_selected),
                            key=f"method_box_{key}",
                            type="primary" if is_selected else "secondary",
                            width="stretch",
                            help=ARCHITECTURES[key].description,
                        ):
                            st.session_state["selected_method"] = key
                            if res_item:
                                st.rerun()
                            elif not selected_doc_ids:
                                st.session_state["workbench_notice"] = "Upload and select a ready PDF first."
                                st.rerun()
                            elif not clean_query:
                                st.session_state["workbench_notice"] = f"Type a question above, then click **{ARCHITECTURES[key].name}** to display its individual answer."
                                st.rerun()
                            else:
                                cached_hit = history_cache.load_cached_results(
                                    fingerprint, clean_query, model=active_model, top_k=settings.top_k
                                )
                                if key in cached_hit or _check_engine_ready(settings):
                                    if _run_single_method(settings, selected_doc_ids, fingerprint, clean_query, key):
                                        st.rerun()
