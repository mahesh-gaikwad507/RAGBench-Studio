"""RAGBench Studio: Two-interface PDF Question Lab (1: Upload, Ask & Individual RAG; 2: Compare Timing & Accuracy)."""
import streamlit as st

from backend.app.config import load_settings, resolve_active_backend
from backend.app.health import check_cloud_api, check_ollama
from backend.app.registry import ARCHITECTURES
from ui import ask_view, results_view, theme, upload_view
from ui.method_catalog import METHOD_INSIGHTS

st.set_page_config(
    page_title="RAGBench Studio",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

theme.inject()
settings = load_settings()

st.session_state.setdefault("active_interface", "front")

ready_docs = upload_view.ready_documents(settings)
total_chunks = upload_view.total_indexed_chunks(settings)

active_provider, active_model, active_key = resolve_active_backend(settings)
if active_provider in ("groq", "gemini", "huggingface"):
    base_url = getattr(settings, f"{'hf' if active_provider == 'huggingface' else active_provider}_base_url")
    engine_status = check_cloud_api(active_key, base_url, timeout=1.5)
else:
    engine_status = check_ollama(settings.ollama_base_url, active_model, timeout=1.5)

exp = st.session_state.get("experiment")

theme.hero(
    ready_docs=len(ready_docs),
    total_chunks=total_chunks,
    engine_status=engine_status,
    model_name=active_model,
    provider=active_provider,
    architectures=ARCHITECTURES,
    method_insights=METHOD_INSIGHTS,
    results=(exp or {}).get("results"),
)

with st.container(key="nav_tabs"):
    nav1, nav2, nav_tech = st.columns([1.6, 2.05, 2.3], gap="small")
    with nav1:
        if st.button(
            "1 · Upload & Ask",
            key="nav_front_btn",
            type="primary" if st.session_state["active_interface"] == "front" else "secondary",
            width="stretch",
        ):
            st.session_state["active_interface"] = "front"
            st.rerun()
    with nav2:
        if st.button(
            "2 · Compare Timing & Accuracy",
            key="nav_compare_btn",
            type="primary" if st.session_state["active_interface"] == "compare" else "secondary",
            width="stretch",
        ):
            st.session_state["active_interface"] = "compare"
            st.rerun()
    with nav_tech:
        st.markdown(
            '<div class="nav-tech-badge">CHUNK ▸ EMBED ▸ RETRIEVE ▸ RANK ▸ EVALUATE</div>',
            unsafe_allow_html=True,
        )

st.write("")

if st.session_state["active_interface"] == "front":
    vault_col, work_col = st.columns([1.0, 2.05], gap="medium")
    with vault_col:
        selected_doc_ids = upload_view.render_vault(settings)
    with work_col:
        ask_view.render_front_workbench(settings, selected_doc_ids)

    exp = st.session_state.get("experiment")
    selected_method = st.session_state.get("selected_method", "naive")
    if exp and exp.get("results"):
        st.write("")
        results_view.render_individual_answer(exp, selected_method)
else:
    if st.button("← Back to Upload & Ask", key="back_to_front_btn"):
        st.session_state["active_interface"] = "front"
        st.rerun()
    st.write("")
    results_view.render_compare_interface(st.session_state.get("experiment"))
