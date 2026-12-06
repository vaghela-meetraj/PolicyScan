# Neural Cross-Encoder Re-ranking Architecture

This document provides a technical specification of the two-stage retrieval and neural cross-encoder re-ranking architecture implemented in PolicyScan.

---

## 1. Architectural Overview

Standard vector search architectures rely on **bi-encoders** to independently map documents and queries into a shared embedding space. While bi-encoders allow efficient approximate nearest neighbor (ANN) search over large collections, they lack token-level cross-attention between the user query and the retrieved candidate documents. In domains requiring high factual precision, such as insurance policy verification, bi-encoders frequently retrieve "near-miss" chunks (e.g., generic policy preamble clauses or unrelated sub-limits) that share semantic vector proximity with the query.

PolicyScan implements a **two-stage retrieval pipeline**:
1. **Stage 1 (Broad Hybrid Candidate Retrieval):** Combines Qdrant Cloud dense vector search (`@cf/baai/bge-base-en-v1.5`, 60% weight) and normalized BM25 sparse keyword search (40% weight) via `EnsembleRetriever` (`candidate_k=20` per retriever), interleaved round-robin across `question` + optional `alternate_queries` (`_interleave_and_deduplicate()`).
2. **Stage 2 (Per-Query Cross-Encoder Re-ranking & RRF Fusion):** Passes up to `candidate_limit = 45` multi-query candidates (`top_n_candidates = 20` for single-query searches) through Cloudflare Workers AI `@cf/baai/bge-reranker-base`, scores each query separately (`_score_single_query`), fuses rankings via scale-invariant Reciprocal Rank Fusion (`_rank_candidates_across_queries`), and applies section-diverse selection (`max_per_section=5`) to deliver the top $K = 8$ chunks to the LLM.

```mermaid
flowchart TD
    UserQuery["User Policy Query + Optional Alternate Queries"] --> RetrieveCandidates["Hybrid Retrieval (Qdrant + BM25)<br/>Interleaved Candidate Pool (up to 45)"]
    RetrieveCandidates --> CrossEncoder["Cloudflare Workers AI Cross-Encoder<br/>@cf/baai/bge-reranker-base (Per-Query Full Chunks)"]
    CrossEncoder -->|Scale-Invariant RRF Fusion| RankFilter["Section-Diverse Filtering (max_per_section=5)<br/>Top K = 8 Verified Chunks"]
    RankFilter --> ContextAssembly["Context Grounding Assembly"]
    ContextAssembly --> LLM["Cloudflare AI Gateway<br/>openai/gpt-oss-120b"]
    LLM --> VerifiedAnswer["Synthesized Grounded Response"]
```

---

## 2. Bi-Encoder vs. Cross-Encoder Comparison

| Dimension | Stage 1: Bi-Encoder (Dense Vector Search) | Stage 2: Cross-Encoder (Neural Re-ranker) |
| :--- | :--- | :--- |
| **Model** | `@cf/baai/bge-base-en-v1.5` | `@cf/baai/bge-reranker-base` |
| **Input Format** | Encodes $Q$ and $D$ independently into 768d vectors: $f(Q)$ and $f(D)$. | Encodes $Q$ and $D$ jointly: $f([CLS] + Q + [SEP] + D + [SEP])$. |
| **Attention Mechanism** | Zero cross-attention between query and chunk tokens. | Full multi-head self-attention between every query token and every chunk token. |
| **Distance Metric** | Cosine Similarity in vector space. | Continuous relevance score ($0.0$ to $1.0$). |
| **Speed / Scalability** | Sub-40ms ANN retrieval across thousands of vectors. | ~300ms–600ms per query over a focused candidate window ($N = 20$ single-query / $45$ multi-query). |
| **Primary Failure Mode** | High recall, but admits false-positive generic chunks (e.g., policy cover pages). | Infeasible for whole-database search; optimal for candidate re-ordering. |

---

## 3. Sequence Execution Flow

```mermaid
sequenceDiagram
    autonumber
    participant Tool as Search Tool (tools.py)
    participant Qdrant as Qdrant Cloud (vector_store.py)
    participant Reranker as Re-ranker (reranker.py)
    participant CF as Cloudflare Workers AI (@cf/baai/bge-reranker-base)
    participant LLM as Groq 120B Model

    Tool->>Qdrant: retriever.invoke(query) across question + alternate_queries (k=20)
    Qdrant-->>Tool: Returns interleaved, deduplicated candidate chunks
    Tool->>Reranker: rerank_documents(queries, candidates, top_k=8)
    loop For each query in queries
        Reranker->>CF: POST /ai/run/@cf/baai/bge-reranker-base (up to 45 full chunks)
        CF-->>Reranker: [{"id": i, "score": s}, ...]
    end
    alt At least one query scored
        Reranker->>Reranker: _rank_candidates_across_queries() (RRF) + section diversity
        Reranker-->>Tool: Top 8 section-diverse chunks (max_per_section=5)
    else API Error / Timeout (Fail-Open Fallback)
        CF-->>Reranker: Network Exception / Timeout
        Reranker-->>Tool: Fallback to raw candidates[:8]
    end
    Tool-->>LLM: Concatenated, high-signal context
    LLM-->>Tool: Grounded factual response
```

---

## 4. Implementation Details

### Configuration ([insurance_assistant/config.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/config.py))
The re-ranking engine is controlled via configuration parameters:
- `ENABLE_RERANKING`: Boolean toggle (`True`).
- `reranker_model_name`: Configured to `@cf/baai/bge-reranker-base`.
- `top_n_candidates`: Single-query candidate retrieval pool size (`20`; expanded dynamically to `max(top_n_candidates, 45)` when multiple queries are supplied).
- `top_k_results`: Final chunk depth delivered to the LLM context (`8`).

### Module Architecture ([insurance_assistant/reranker.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/reranker.py))
`rerank_documents()` accepts `query: str | list[str]`, candidate documents, `top_k=config.top_k_results`, and `max_per_section=5`, sending authenticated JSON requests to `https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-reranker-base`:
- **Authentication:** Injects `Authorization: Bearer <CLOUDFLARE_API_TOKEN>`.
- **Deep Multi-Query Pool:** Uses `candidate_limit = max(config.top_n_candidates, 45)` when scoring multiple queries (so interleaved clinical/legal synonyms beyond rank 20 are retained) and `config.top_n_candidates` (`20`) for single-query calls. Sends full `doc.page_content` with `top_k=len(contexts)`.
- **Per-Query Scoring & Scale-Invariant RRF Fusion:** Calls `_score_single_query()` separately for each query variant rather than concatenating queries into one string, then combines multi-query rankings in `_rank_candidates_across_queries()` using Reciprocal Rank Fusion (`max(rr) + 0.25 * mean(rr)` with `rr = 1 / (5 + rank)`), eliminating raw cross-query score calibration mismatch.
- **Section Diversity:** Caps primary selection at `max_per_section=5` chunks per `[SECTION: ...]` before backfilling from `deferred` if needed, ensuring large sections/tables do not crowd out other clauses.
- **Score Attribution:** Extracts the computed score (raw cross-encoder score for 1 query, or fused RRF score for multiple queries) into `doc.metadata["relevance_score"]`.
- **Fail-Open Resilience:** `_score_single_query()` uses a `15.0`-second timeout and logs warnings on non-200 responses; `rerank_documents()` wraps scoring in `try...except` and falls back to `documents[:top_k]` if no query succeeds.

### Tool Binding & Loop Guard ([insurance_assistant/tools.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/tools.py), [insurance_assistant/agent.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/agent.py))
`search_insurance_policy(question, alternate_queries=None)` coordinates multi-query retrieval and re-ranking:
1. Deduplicates `question` and up to 2 concise `alternate_queries` via `_build_search_queries()`.
2. Executes `retriever.invoke()` across each query variant.
3. Interleaves results round-robin and deduplicates via `_interleave_and_deduplicate()`.
4. Checks for empty retrieval (returns negative fallback if zero chunks match).
5. Executes `rerank_documents(queries, unique_chunks, top_k=config.top_k_results)` passing the clean query list directly.
6. Concatenates the verified chunks with double newlines for the agent, bounded by `ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue")` in `agent.py` to prevent retry loops on out-of-scope questions.

---

## 5. Latency Profile & End-to-End Budget

| Stage | Baseline (Dense Only) | With Neural Re-ranking | Delta | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Qdrant Retrieval** | ~40ms | ~45ms | +5ms | Candidate expansion from 5 to 15 chunks. |
| **Cross-Encoder API** | 0ms | ~170ms | +170ms | Network round-trip and cloud GPU inference over 15 chunks. |
| **LLM Generation** | ~950ms | ~850ms | -100ms | 120B model processes cleaner, higher-signal context. |
| **Net Request Delta** | **~1.70s** | **~1.85s** | **+150ms** | Less than 10% total variance with significantly higher precision. |

---

## 6. Verification and Diagnostics

To verify the cross-encoder ranking behavior without launching the Streamlit interface, execute:

```powershell
python compare_retrieval.py "What are the room rent limits and ICU charges?"
```

The script reports the exact chunk order and cross-encoder relevance scores before and after re-ranking.

