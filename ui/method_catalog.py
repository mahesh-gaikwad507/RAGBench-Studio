"""Rich architectural metadata for each RAG method displayed in the Insights panel."""
from __future__ import annotations

METHOD_INSIGHTS: dict[str, dict] = {
    "naive": {
        "badge": "Baseline",
        "accent": "#0F766E",
        "summary": "Single-pass semantic vector search followed directly by grounded answer generation.",
        "steps": [
            "Encode the question into a dense embedding vector.",
            "Fetch the top-K semantically closest document chunks from ChromaDB.",
            "Prompt the local LLM to answer strictly from those chunks with [page] citations.",
        ],
        "best_for": "Direct, single-fact questions where wording matches document concepts closely.",
        "tradeoff": "Fastest and lowest token cost, but can miss exact IDs/keywords or multi-part context.",
    },
    "advanced": {
        "badge": "Query Rewrite + Rerank",
        "accent": "#0369A1",
        "summary": "Expands the query with an LLM rewrite, widens candidate recall, and cross-encoder reranks.",
        "steps": [
            "Rewrite the user question into a richer search query.",
            "Retrieve candidate chunks for both original and rewritten queries.",
            "Score every candidate pair with a Cross-Encoder reranker and keep top-K.",
        ],
        "best_for": "Paraphrased, nuanced, or complex questions needing higher passage precision.",
        "tradeoff": "Noticeably better ranking than Naive RAG, at the cost of cross-encoder compute.",
    },
    "hybrid": {
        "badge": "Dense + BM25 RRF",
        "accent": "#7C3AED",
        "summary": "Fuses semantic embeddings with exact BM25 keyword matching using Reciprocal Rank Fusion.",
        "steps": [
            "Run dense vector search for conceptual similarity.",
            "Run Okapi BM25 keyword search for exact terms, numbers, codes, and names.",
            "Merge both ranked lists via Reciprocal Rank Fusion (RRF) before answering.",
        ],
        "best_for": "Technical PDFs, policy clauses, IDs, dates, acronyms, and exact terminology.",
        "tradeoff": "Minimal latency overhead over Naive RAG while fixing blind spots of pure vectors.",
    },
    "graph": {
        "badge": "Knowledge Graph",
        "accent": "#B45309",
        "summary": "Builds a validated entity-relation graph once per PDF and traverses 1-hop links at query time.",
        "steps": [
            "Extract (subject, relation, object) triples and reject ungrounded entities (one-time build).",
            "Identify key entities in the question and link them to stored graph nodes.",
            "Traverse graph edges to gather connected passages and inject structured facts.",
        ],
        "best_for": "Questions connecting people, entities, dependencies, or relationships across sections.",
        "tradeoff": "Initial graph build takes a few minutes once; falls back to vector search if no links match.",
    },
    "corrective": {
        "badge": "Self-Correcting",
        "accent": "#059669",
        "summary": "Grades retrieved passages for relevance and falls back to rewritten Hybrid search if weak.",
        "steps": [
            "Retrieve initial top-K passages via vector search.",
            "Ask the LLM relevance grader to filter out off-topic passages.",
            "If nothing is relevant, rewrite the query and re-retrieve via Hybrid (Vector + BM25).",
        ],
        "best_for": "Ambiguous queries or noisy documents where initial vector hits may be off-target.",
        "tradeoff": "Extra grading call(s), preventing irrelevant context from polluting the answer.",
    },
    "self_rag": {
        "badge": "Self-Reflection",
        "accent": "#DC2626",
        "summary": "Checks whether retrieval is needed, filters evidence, and verifies answer support before returning.",
        "steps": [
            "Decide if the question requires consulting the document.",
            "Grade retrieved passages for relevance before generating a draft answer.",
            "Verify whether the draft is supported; retry with wider Hybrid search or decline if unsupported.",
        ],
        "best_for": "High-stakes questions where hallucinating an unsupported claim must be avoided.",
        "tradeoff": "Higher LLM call count (4–6+ calls) in exchange for strict support verification.",
    },
    "adaptive": {
        "badge": "Dynamic Router",
        "accent": "#2563EB",
        "summary": "Classifies question complexity and routes to the best-fit RAG pipeline automatically.",
        "steps": [
            "Classify the question as simple, keyword, complex, or multi-hop.",
            "Route simple -> Naive, keyword -> Hybrid, complex -> Advanced, multi-hop -> Agentic.",
            "Execute the selected strategy while tracking classification + execution metrics.",
        ],
        "best_for": "Mixed workloads balancing speed on easy questions with depth on hard ones.",
        "tradeoff": "Accuracy depends on the initial router classification accuracy.",
    },
    "agentic": {
        "badge": "Autonomous Loop",
        "accent": "#9333EA",
        "summary": "Runs a bounded Plan -> Act -> Observe search loop choosing vector or keyword tools iteratively.",
        "steps": [
            "Inspect gathered evidence and plan the next best action (vector, keyword, or answer).",
            "Execute search tool calls up to bounded iteration and time budgets.",
            "Synthesize the final cited answer once sufficient multi-angle evidence is collected.",
        ],
        "best_for": "Multi-hop questions requiring several distinct lookups across different pages.",
        "tradeoff": "Highest latency and token usage, but strongest iterative evidence gathering.",
    },
}
