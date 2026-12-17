# PolicyScan

An Agentic Retrieval-Augmented Generation (RAG) assistant for querying and analyzing insurance policy documents.

Powered by LangChain, Cloudflare AI Gateway & Workers AI, Groq (`openai/gpt-oss-120b`), Qdrant Cloud, and Streamlit.

---

## Features

- **Modular Architecture:** Organized modules under `insurance_assistant/` handling document loading, repeated-banner cleaning, header-aware splitting, embeddings, vector indexing, agent execution, safety guardrails, tracing, and logging.
- **Cloud Vector Storage:** Managed Qdrant Cloud vector database (`Insurance_AssistantD2_cf` collection, 117 points) with Cloudflare Workers AI embeddings (`@cf/baai/bge-base-en-v1.5`), eliminating local disk vector dependencies and supporting stateless container deployment.
- **Boilerplate Cleaning & 2-Level Clause-Aware Chunking:** Ingestion cleaner in `insurance_assistant/document_loader.py` strips repeated PDF page headers/footers via frequency detection (`min_repeats=8`, `93,890 -> 70,817` chars). Structural splitter in `insurance_assistant/splitter.py` (`chunk_size=900`, `chunk_overlap=200`) splits cleanly at numbered clauses (`\n(?=\d+\.\s)`), paragraphs, and bullets (`\n(?=[•])`), and prepends `[SECTION: <TITLE>]` and `[CLAUSE: <SUBHEADER>]` breadcrumbs (`add_start_index=True`) to eliminate clause inversion and orphan waiver bullets.
- **Sparse-Dense Hybrid Retrieval:** Multi-modal retrieval via `EnsembleRetriever` combining Qdrant dense semantic vectors (60% weight) with punctuation/case-normalized BM25 sparse keyword matching (`_bm25_tokenize`, 40% weight) to eliminate semantic blind spots on exact statutory clauses and locations.
- **Two-Stage Neural Re-ranking & Per-Query RRF Fusion:** Integrated neural cross-encoder (`@cf/baai/bge-reranker-base` via Cloudflare Workers AI) in `insurance_assistant/reranker.py`. Scores each query variant separately across the full deduplicated multi-query candidate pool (no arbitrary cap or character truncation; $N=20$ per query retriever call), fuses rankings via scale-invariant Reciprocal Rank Fusion (`_rank_candidates_across_queries`), and applies section-diverse filtering (`max_per_section=3`), delivering the top $K=8$ diverse chunks to the LLM.
- **Turn-Based Interaction Lock:** Synchronous conversational state locking in the Streamlit UI (`is_processing`) that disables chat input and action buttons until the current response is received and verified, preventing race conditions and duplicate executions.
- **Cloudflare AI Gateway Integration:** Unified proxy routing via Cloudflare AI Gateway with edge caching, automated retries, and Bring Your Own Key (BYOK) secret aliases. Implements dual-key load balancing (splitting input guardrails to the primary key alias and output guardrails to the backup key alias) with automatic fallback to `openai/gpt-oss-20b` and a 15-second client-side failover timeout.
- **Typed Multi-Query Tool-Assisted Retrieval & Loop Guard:** LangChain ReAct agent equipped with typed query-role search `search_insurance_policy(primary_query, restriction_query, synonym_query)` in `insurance_assistant/tools.py` (with transient backoff retries in `_invoke_with_retry`), merged via round-robin interleaving (`_interleave_and_deduplicate`), bounded by `ToolCallLimitMiddleware(run_limit=2)` in `insurance_assistant/agent.py`.
- **Bidirectional Safety Guardrails:** Dedicated guardrail module (`insurance_assistant/guardrails.py`) running `openai/gpt-oss-safeguard-20b` in JSON mode to evaluate user queries (screening for potential prompt injections, jailbreak attempts, and fraud requests) and assistant responses (screening for prompt leaks, credential disclosure, and fraudulent advice). Includes a 0ms fast-path bypass for polite greetings.
- **Production-Grade Generic System Prompt:** Domain-agnostic prompt in `insurance_assistant/config.py` enforcing 6 core contract interpretation rules (Grounding, Precedence & Scoping, Precision & Completeness, Calculations, Search Strategy, and Refusals & Directness) with zero hardcoded test-case bias.
- **LangSmith Tracing:** Integrated tracing configuration for tracking end-to-end request latency, tool execution, and token usage via LangSmith.
- **Day-Wise Structured Logging:** Centralized logging module configured to write runtime events simultaneously to the console and to date-organized directories (`logs/YYYY-MM-DD/run_*.log`).
- **Streamlit Web UI:** Chat interface with SVG icons, user/assistant message alignment, and sample query buttons.
- **Automated Quality Evaluation:** Integrated LLM-as-a-judge evaluation suite (`insurance_assistant/evaluation.py` and `evaluate.py`) powered by `openevals` and LangSmith. Evaluates 50 benchmark cases across all 4 axes of the RAG Triad (`policyscan-eval-2f01bdfa` — Answer Relevance: **100.0%** [50/50], Correctness: **92.0%** [46/50], Groundedness: **98.0%** [49/50], Retrieval Relevance: **97.9%** [46/47 in-policy cases]) under zero-cache live conditions.
- **CLI Runner:** Script interface for running demo queries from the terminal via `main.py`.

---

## Project Structure

```text
PolicyScan/
├── app.py                     # Streamlit Web UI application
├── main.py                    # CLI entry point for batch testing
├── evaluate.py                # CLI runner for LangSmith RAG Triad evals
├── compare_retrieval.py       # Diagnostic CLI for hybrid retrieval vs. cross-encoder reranking
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables template
├── .gitignore                 # Git exclusion rules
├── assets/                    # UI vector icons (assistant & user SVGs)
│   ├── assistant.svg
│   └── user.svg
├── data/                      # Policy documents
│   ├── apex_health_insurance.txt
│   └── policy.txt
├── docs/                      # Technical documentation & engineering guides
│   ├── 01 Logger.md           # In-depth guide to production logging architecture
│   ├── 02 Tracing.md          # Guide to LLM tracing, observability, and LangSmith
│   ├── 03 QdrantDB.md         # Guide to Qdrant Cloud architecture and migration
│   ├── 04 LLM Gateways.md     # Guide to Cloudflare AI Gateway, BYOK aliases, and multi-tier routing
│   ├── 05 Reranker.md         # Guide to neural cross-encoder re-ranking architecture and RRF fusion
│   ├── 06 Evaluation.md       # Guide to LLM-as-a-judge evaluation suite and error analysis
│   ├── 07 LangSmith SmithDB Migration.md # Guide to LangSmith v2 SmithDB run queries
│   └── 08 Cloudflare Workers AI Migration.md # Guide to Workers AI embeddings/reranker migration & fixes
└── insurance_assistant/       # Core modular RAG package
    ├── __init__.py            # Package initialization
    ├── config.py              # Centralized secrets, hyperparameters & system prompt
    ├── document_loader.py     # Document ingestion & repeated page-banner cleaner
    ├── splitter.py            # Header-aware structural clause chunking
    ├── embeddings.py          # Cloudflare Workers AI embedding wrapper (@cf/baai/bge-base-en-v1.5)
    ├── vector_store.py        # Qdrant Cloud + BM25 hybrid retrieval integration
    ├── reranker.py            # Cloudflare Workers AI cross-encoder re-ranking & RRF fusion
    ├── gateway.py             # Cloudflare AI Gateway client factory and header management
    ├── tools.py               # LangChain multi-query search tool factory
    ├── llm.py                 # LLM initialization with gateway fallback routing
    ├── agent.py               # LangChain ReAct agent with ToolCallLimitMiddleware
    ├── guardrails.py          # Input and output safety guardrails (JSON policy validation)
    ├── logger.py              # Day-wise logging setup (File & Stream handlers)
    ├── tracing.py             # LangSmith tracing status validation
    ├── evaluation.py          # Evaluation harness, test cases, and judge evaluators
    └── pipeline.py            # End-to-end RAG orchestrator
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/vaghela-meetraj/PolicyScan.git
cd PolicyScan
```

### 2. Set Up Virtual Environment
```powershell
# Using uv (fast)
uv venv virtenv
.\virtenv\Scripts\activate

# Or using standard python
python -m venv virtenv
.\virtenv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root based on `.env.example` (model names and retrieval hyperparameters are configured directly in `insurance_assistant/config.py`):
```env
# LLM API Key
GROQ_API_KEY=your_groq_api_key_here

# Qdrant Cloud Vector Database
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_URL=your_qdrant_cluster_url_here

# Cloudflare Workers AI (Embeddings & Reranker) & AI Gateway
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_GATEWAY_ID="your_gateway_id_here"

# Observability & Tracing (LangSmith)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT="PolicyScan"

# Evaluation Judge API (Optional)
JUDGE_API_KEY=your_judge_api_key_here
```

---

## Usage

### Run the Streamlit Web UI
Launch the interactive chat interface in your browser:
```powershell
python -m streamlit run app.py
```
Access the interface at `http://localhost:8501`.

### Run the CLI Batch Runner
Run demo queries in the terminal:
```powershell
python main.py
```

### Run Automated Quality Evaluation
Run correctness and groundedness evaluations using the Judge LLM and stream results to LangSmith:
```powershell
python evaluate.py
```

---

## Documentation

- **Logging Guide:** For architectural details on handlers, formatters, log levels, and production practices, refer to [01 Logger.md](docs/01%20Logger.md).
- **Tracing Guide:** For details on end-to-end request journeys, spans, token consumption, and LangSmith integration, refer to [02 Tracing.md](docs/02%20Tracing.md).
- **Qdrant Migration Guide:** For architectural details on cloud vector storage, network transport, collection schema, and migration from FAISS, refer to [03 QdrantDB.md](docs/03%20QdrantDB.md).
- **AI Gateway Architecture Guide:** For technical specifications on Cloudflare AI Gateway integration, BYOK aliases, failover chains, and edge caching dynamics, refer to [04 LLM Gateways.md](docs/04%20LLM%20Gateways.md).
- **Neural Re-ranking Architecture Guide:** For technical specifications on cross-encoder mechanics, per-query RRF fusion, uncapped multi-query candidate pooling ($N=20$ per retriever call $\to K=8$), section-diverse filtering (`max_per_section=3`), fail-open fallback, and latency analysis, refer to [05 Reranker.md](docs/05%20Reranker.md).
- **Automated Evaluation & RAG Triad Guide:** For technical specifications on the LLM-as-a-judge benchmark harness, RAG Triad metrics (Answer Relevance, Groundedness, Retrieval Relevance, Correctness), rate-limit engineering, and error analysis, refer to [06 Evaluation.md](docs/06%20Evaluation.md).
- **LangSmith SmithDB Migration Guide:** For details on migrating evaluation helper scripts from legacy v1 `list_runs()` to SmithDB v2 `client.runs.query()`, refer to [07 LangSmith SmithDB Migration.md](docs/07%20LangSmith%20SmithDB%20Migration.md).
- **Cloudflare Workers AI Migration Guide:** For details on migrating embeddings and neural re-ranking off Jina AI to Cloudflare Workers AI (`@cf/baai/bge-base-en-v1.5`, `@cf/baai/bge-reranker-base`) and fixing cross-query calibration, refer to [08 Cloudflare Workers AI Migration.md](docs/08%20Cloudflare%20Workers%20AI%20Migration.md).

---

## Tech Stack

- **Framework:** [LangChain](https://www.langchain.com/)
- **AI Gateway & Proxy:** [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/)
- **LLM Engine:** [Groq](https://groq.com/) (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`)
- **Guardrails Engine:** [Groq](https://groq.com/) (`openai/gpt-oss-safeguard-20b`)
- **Embeddings:** [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) (`@cf/baai/bge-base-en-v1.5`)
- **Neural Re-ranker:** [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) (`@cf/baai/bge-reranker-base`)
- **Vector Database:** [Qdrant Cloud](https://qdrant.tech/)
- **Observability:** [LangSmith](https://smith.langchain.com/)
- **Web UI:** [Streamlit](https://streamlit.io/)
- **Environment Management:** [uv](https://github.com/astral-sh/uv) / `venv`
