"""Heavy objects are created once and reused across reruns."""
import streamlit as st

from backend.app.cache.joblib_store import ComputeJoblibCache, PDFJoblibCache
from backend.app.config import resolve_active_backend
from backend.app.database.repository import DocumentRepository
from backend.app.database.session import init_db
from backend.app.ingestion.embeddings import Embedder
from backend.app.llm.hf_provider import HFInferenceProvider, OpenAICompatibleProvider
from backend.app.llm.ollama_provider import OllamaProvider
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.vector_store.chroma_store import ChromaVectorStore


@st.cache_resource
def get_repo(db_path: str) -> DocumentRepository:
    init_db(db_path)
    return DocumentRepository(db_path)


@st.cache_resource
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


@st.cache_resource
def get_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)


@st.cache_resource
def get_store(chroma_dir: str) -> ChromaVectorStore:
    return ChromaVectorStore(chroma_dir)


@st.cache_resource
def get_history_cache(cache_dir: str) -> PDFJoblibCache:
    return PDFJoblibCache(cache_dir)


@st.cache_resource
def get_compute_cache(cache_dir: str) -> ComputeJoblibCache:
    return ComputeJoblibCache(cache_dir)


def get_llm(s, *, provider: str | None = None, model: str | None = None, api_key: str | None = None, hf_token: str | None = None):
    resolved_provider, resolved_model, resolved_key = resolve_active_backend(s)
    active_provider = (provider or resolved_provider).lower()
    active_model = model or resolved_model
    key = (api_key if api_key is not None else (hf_token if hf_token is not None else resolved_key)).strip()

    if active_provider == "groq":
        return OpenAICompatibleProvider(
            api_token=key,
            model=active_model,
            base_url=s.groq_base_url,
            provider_name="groq",
            temperature=s.temperature,
            max_tokens=s.max_new_tokens,
            seed=s.seed,
        )
    if active_provider == "gemini":
        return OpenAICompatibleProvider(
            api_token=key,
            model=active_model,
            base_url=s.gemini_base_url,
            provider_name="gemini",
            temperature=s.temperature,
            max_tokens=s.max_new_tokens,
            seed=s.seed,
        )
    if active_provider == "huggingface":
        return HFInferenceProvider(
            api_token=key,
            model=active_model,
            base_url=s.hf_base_url,
            temperature=s.temperature,
            max_tokens=s.max_new_tokens,
            seed=s.seed,
        )
    return OllamaProvider(
        s.ollama_base_url,
        active_model,
        temperature=s.temperature,
        num_ctx=s.ollama_num_ctx,
        max_tokens=s.max_new_tokens,
        seed=s.seed,
    )
