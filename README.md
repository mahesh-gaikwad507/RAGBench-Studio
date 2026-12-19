# PDF Question Lab (RAGBench Studio)

Upload a PDF, ask one question, and compare 8 RAG methods side by side: answer, accuracy and time.

## First-time setup
    python -m venv .venv
    .venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env            # macOS/Linux: cp
    ollama list                       # qwen2.5:7b must be listed (this app never pulls models)
    streamlit run app.py

First use downloads small helper models from Hugging Face once: the search model (~130 MB) on the first
PDF, and the re-ranking model (~90 MB) the first time Advanced RAG runs.

## Tests
    pytest -v

## How scores are produced
- **Time**: wall-clock seconds for the question, measured with `time.perf_counter()`. One-time preparation
  (PDF indexing, the Graph RAG document map) is measured separately and excluded.
- **Accuracy**: an *AI-judged estimate*. The local model grades every answer against a shared pool of the passages
  the methods found. It is not human-verified. If you type the correct answer, accuracy becomes word overlap
  (F1) with your answer instead.
- No winner is declared from a single metric. Each run is saved to `experiments/exp_*.json` with the full
  configuration, prompts' outputs, decisions, passages and metrics.

## Method notes (honest variants)
- Self-RAG is a *Self-RAG-inspired* prompt-based pipeline (no trained reflection tokens).
- Agentic RAG is a bounded plan/act/observe loop written directly in Python (no agent framework).
- Graph RAG extracts triples with the local model, rejects any whose entities are not in the source text,
  and stores the graph in SQLite. It covers up to GRAPH_MAX_CHUNKS passages per document (evenly sampled).
- Chunks are 300 words with 60 overlap (500 words would exceed the 512 word-piece limit of the search model).
