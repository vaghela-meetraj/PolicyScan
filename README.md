# PolicyScan

An Agentic Retrieval-Augmented Generation (RAG) assistant for querying and analyzing insurance policy documents.

Powered by LangChain, Cloudflare AI Gateway, Groq (`openai/gpt-oss-120b`), Jina AI Embeddings, Qdrant Cloud, and Streamlit.

---

## Features

- **Modular Architecture:** Organized modules under `insurance_assistant/` handling document loading, repeated-banner cleaning, header-aware splitting, embeddings, vector indexing, agent execution, safety guardrails, tracing, and logging.
- **Cloud Vector Storage:** Managed Qdrant Cloud vector database (`Insurance_AssistantD2` collection, 115 points) with Jina AI embeddings, eliminating local disk vector dependencies and supporting stateless container deployment.
- **Boilerplate Cleaning & Clause-Aware Chunking:** Ingestion cleaner in `insurance_assistant/document_loader.py` strips repeated PDF page headers/footers via frequency detection (`min_repeats=8`, `93,890 -> 70,817` chars). Structural splitter in `insurance_assistant/splitter.py` (`chunk_size=900`, `chunk_overlap=200`) respects numbered clause boundaries (`\n(?=\d+\.\s)`), detects colon-terminated and standalone subsections, and prepends `[SECTION: <TITLE>]` to eliminate clause inversion.
- **Sparse-Dense Hybrid Retrieval:** Multi-modal retrieval via `EnsembleRetriever` combining Qdrant dense semantic vectors (60% weight) with punctuation/case-normalized BM25 sparse keyword matching (`_bm25_tokenize`, 40% weight) to eliminate semantic blind spots on exact statutory clauses and locations.
- **Two-Stage Neural Re-ranking:** Integrated neural cross-encoder (`jina-reranker-v2-base-multilingual`) in `insurance_assistant/reranker.py`. Scores full-text chunks across $N=20$ (`top_n = len(candidates)`) and applies section-diverse filtering (`max_per_section=2`), delivering the top $K=8$ diverse chunks to the LLM.
- **Turn-Based Interaction Lock:** Synchronous conversational state locking in the Streamlit UI (`is_processing`) that disables chat input and action buttons until the current response is received and verified, preventing race conditions and duplicate executions.
- **Cloudflare AI Gateway Integration:** Unified proxy routing via Cloudflare AI Gateway with edge caching, automated retries, and Bring Your Own Key (BYOK) secret aliases. Implements dual-key load balancing (splitting input guardrails to the primary key alias and output guardrails to the backup key alias) with automatic fallback to `openai/gpt-oss-20b` and a 15-second client-side failover timeout.
- **Multi-Query Tool-Assisted Retrieval:** LangChain ReAct agent equipped with `search_insurance_policy(question, alternate_queries)` in `insurance_assistant/tools.py`, allowing the LLM to supply up to 2 formal/synonym alternate queries merged via round-robin interleaving (`_interleave_and_deduplicate`).
- **Bidirectional Safety Guardrails:** Dedicated guardrail module (`insurance_assistant/guardrails.py`) running `openai/gpt-oss-safeguard-20b` in JSON mode to evaluate user queries (screening for potential prompt injections, jailbreak attempts, and fraud requests) and assistant responses (screening for prompt leaks, credential disclosure, and fraudulent advice). Includes a 0ms fast-path bypass for polite greetings.
- **Production-Grade Generic System Prompt:** Domain-agnostic prompt in `insurance_assistant/config.py` enforcing 5 core contract interpretation rules (Strict Grounding, Legal Precedence of Exclusions, Contract Precision, Step-by-Step Calculations, and Out-of-Scope Refusals) with zero hardcoded test-case bias.
- **LangSmith Tracing:** Integrated tracing configuration for tracking end-to-end request latency, tool execution, and token usage via LangSmith.
- **Day-Wise Structured Logging:** Centralized logging module configured to write runtime events simultaneously to the console and to date-organized directories (`logs/YYYY-MM-DD/run_*.log`).
- **Streamlit Web UI:** Chat interface with SVG icons, user/assistant message alignment, and sample query buttons.
- **Automated Quality Evaluation:** Integrated LLM-as-a-judge evaluation suite (`insurance_assistant/evaluation.py` and `evaluate.py`) powered by `openevals` and LangSmith. Evaluates 50 benchmark cases across all 4 axes of the RAG Triad (`policyscan-eval-be74a6a7` — Answer Relevance: **100.0%**, Retrieval Relevance: **90.0%** [**95.7%** on the 47 in-policy cases], Groundedness: **88.0%**, Correctness: **82.0%**) under zero-cache live conditions.
- **CLI Runner:** Script interface for running demo queries from the terminal via `main.py`.

---

## Project Structure

```text
PolicyScan/
├── app.py                     # Streamlit Web UI application
├── main.py                    # CLI entry point for batch testing
├── evaluate.py                # CLI runner for LangSmith correctness & groundedness evals
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables template
├── .gitignore                 # Git exclusion rules
├── assets/                    # UI vector icons (assistant & user SVGs)
│   ├── assistant.svg
│   └── user.svg
├── data/                      # Policy documents & local vector stores
│   ├── apex_health_insurance.txt
│   └── policy.txt
├── docs/                      # Technical documentation & engineering guides
│   ├── 01 Logger.md           # In-depth guide to production logging architecture
│   ├── 02 Tracing.md          # Guide to LLM tracing, observability, and LangSmith
│   ├── 03 QdrantDB.md         # Guide to Qdrant Cloud architecture and migration
│   ├── 04 LLM Gateways.md     # Guide to Cloudflare AI Gateway, BYOK aliases, and multi-tier routing
│   ├── 05 Reranker.md         # Guide to neural cross-encoder re-ranking architecture and latency
│   └── 06 Evaluation.md       # Guide to LLM-as-a-judge evaluation suite and error analysis
└── insurance_assistant/       # Core modular RAG package
    ├── __init__.py            # Package initialization
    ├── config.py              # Centralized settings & prompt configuration
    ├── document_loader.py     # Document ingestion (TextLoader)
    ├── splitter.py            # Recursive character chunking
    ├── embeddings.py          # Jina AI embedding model wrapper
    ├── vector_store.py        # Qdrant Cloud vector store integration
    ├── reranker.py            # Neural cross-encoder re-ranking (Jina Reranker v2)
    ├── gateway.py             # Cloudflare AI Gateway client factory and header management
    ├── tools.py               # LangChain search tool factory
    ├── llm.py                 # LLM initialization with gateway fallback routing
    ├── agent.py               # LangChain ReAct agent creator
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
Create a `.env` file in the project root based on `.env.example`:
```env
# LLM & Embedding API Keys
GROQ_API_KEY=your_groq_api_key_here
JINA_API_KEY=your_jina_api_key_here

# Qdrant Cloud Vector Database
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_URL=your_qdrant_cluster_url_here
QDRANT_COLLECTION_NAME="Insurance_AssistantD2"

# Optional: LangSmith Tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT="PolicyScan"

# Optional: Neural Re-ranking & Hybrid Search
ENABLE_RERANKING=true
ENABLE_HYBRID_SEARCH=true
TOP_N_CANDIDATES=20
TOP_K_RESULTS=8

# Optional: Cloudflare AI Gateway & Cache Control
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_GATEWAY_ID="your_gateway_id_here"
CLOUDFLARE_GATEWAY_MAIN="your_primary_key_alias"
CLOUDFLARE_GATEWAY_BACKUP="your_backup_key_alias"
CLOUDFLARE_BACKUP_MODEL="openai/gpt-oss-20b"
CLOUDFLARE_SKIP_CACHE=false

# Optional: LLM Judge & Evaluation
JUDGE_API_KEY=your_gemini_api_key_here
JUDGE_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
JUDGE_MODEL_NAME="gemini-3.1-flash-lite"
EVAL_DATASET_NAME="insurance-policy-qna"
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
- **Neural Re-ranking Architecture Guide:** For technical specifications on cross-encoder mechanics, candidate pooling ($N=20 \to K=8$), section-diverse filtering, fail-open fallback, and latency analysis, refer to [05 Reranker.md](docs/05%20Reranker.md).
- **Automated Evaluation & RAG Triad Guide:** For technical specifications on the LLM-as-a-judge benchmark harness, RAG Triad metrics (Answer Relevance, Groundedness, Retrieval Relevance, Correctness), rate-limit engineering, and error analysis, refer to [06 Evaluation.md](docs/06%20Evaluation.md).
- **LangSmith SmithDB Migration Guide:** For details on migrating evaluation helper scripts from legacy v1 `list_runs()` to SmithDB v2 `client.runs.query()`, refer to [07 LangSmith SmithDB Migration.md](docs/07%20LangSmith%20SmithDB%20Migration.md).

---

## Tech Stack

- **Framework:** [LangChain](https://www.langchain.com/)
- **AI Gateway & Proxy:** [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/)
- **LLM Engine:** [Groq](https://groq.com/) (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`)
- **Guardrails Engine:** [Groq](https://groq.com/) (`openai/gpt-oss-safeguard-20b`)
- **Embeddings:** [Jina AI](https://jina.ai/) (`jina-embeddings-v2-base-en`)
- **Neural Re-ranker:** [Jina AI](https://jina.ai/) (`jina-reranker-v2-base-multilingual`)
- **Vector Database:** [Qdrant Cloud](https://qdrant.tech/)
- **Observability:** [LangSmith](https://smith.langchain.com/)
- **Web UI:** [Streamlit](https://streamlit.io/)
- **Environment Management:** [uv](https://github.com/astral-sh/uv) / `venv`
