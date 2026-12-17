# Cloudflare Workers AI Migration & Multi-Query Reranking Fixes

This document specifies the migration of PolicyScan's embedding and neural re-ranking subsystems from Jina AI to **Cloudflare Workers AI**, the diagnostics from the post-migration benchmark run (`policyscan-eval-2751344f`), and the zero-hardcoding retrieval and agent loop-guard fixes applied afterward.

---

## 1. Architecture Migration Summary

Previously, PolicyScan routed LLM inference through **Cloudflare AI Gateway** while relying on **Jina AI** (`JINA_API_KEY`) for dense embeddings and cross-encoder re-ranking. Consolidating embeddings and re-ranking onto Cloudflare Workers AI eliminates the separate Jina API key/quota dependency under a single Cloudflare account (`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`).

| Subsystem | Before (Jina AI) | After (Cloudflare Workers AI) | Module |
| :--- | :--- | :--- | :--- |
| **Embeddings Model** | `jina-embeddings-v2-base-en` | `@cf/baai/bge-base-en-v1.5` (768d) | `insurance_assistant/embeddings.py` (`CloudflareWorkersAIEmbeddings`) |
| **Qdrant Collection** | `Insurance_AssistantD2` | `Insurance_AssistantD2_cf` (117 chunks) | `insurance_assistant/config.py` |
| **Neural Re-ranker** | `jina-reranker-v2-base-multilingual` | `@cf/baai/bge-reranker-base` | `insurance_assistant/reranker.py` |
| **Required Credentials** | `JINA_API_KEY` + optional CF keys | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | `insurance_assistant/config.py` (`check_api_keys()`) |

### Cloudflare Workers AI Endpoints
- **Embeddings:** `POST https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-base-en-v1.5` (batched in `CloudflareWorkersAIEmbeddings`, `batch_size=32`, `timeout=30.0s`).
- **Reranker:** `POST https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-reranker-base` (`timeout=15.0s`, returning `result.response` items with `id`/`index` and `score`).

---

## 2. Initial Migration Benchmark (`policyscan-eval-2751344f`)

Evaluating the initial Cloudflare Workers AI configuration across the 50-case RAG Triad benchmark (`logs/2026-12-06/run_20261206_162733.log`, with out-of-scope questions skipped in `retrieval_relevance`) yielded:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Answer Relevance** | **100.0% (50/50)** | Unchanged |
| **Factual Correctness** | **90.0% (45/50)** | Up from 82.0% (`41/50`) in `policyscan-eval-be74a6a7` |
| **Context Groundedness** | **86.0% (43/50)** | Compared to 88.0% (`44/50`) |
| **Retrieval Relevance** | **93.6% (44/47)** | 3 in-policy misses: Dental exception, Singapore surgery, Maternity waiting-period premise |

---

## 3. Root Causes Identified in Diagnostics

Inspection of the 3 `retrieval_relevance` misses showed that hybrid retrieval (`@cf/baai/bge-base-en-v1.5` + BM25) already fetched the target clauses into the candidate pool in most cases, and the drops stemmed from four structural issues:

1. **Concatenated Reranker Query String (`tools.py`):**
   Combining `question` and `alternate_queries` into one string (`f"{question} ({'; '.join(alternate_queries[:2])})"`) repeated high-frequency tokens (such as `surgery` and `exception`), biasing `@cf/baai/bge-reranker-base` toward general surgical waiting-period chunks and pushing `Exclusion 15` (Dental) to rank #9 (outside `top_k_results=8`). Scoring `question` cleanly alone ranked `Exclusion 15` at **#1**.
2. **Uncalibrated Cross-Query BGE Scores:**
   Scoring each query separately and taking raw `max(score)` failed because `@cf/baai/bge-reranker-base` scores are not calibrated on the same numerical scale across queries—an unrelated hit on one query variant (`0.056–0.187`) could outscore a `#1` hit on another variant (`0.0104–0.0235`).
3. **Candidate Pool Truncation (`top_n_candidates=20`):**
   `_interleave_and_deduplicate()` interleaves up to 3 query variants round-robin (`40–60` unique chunks). Slicing `documents[:20]` discarded relevant clinical/legal synonym hits sitting at pool positions 21–40 before cross-encoder scoring.
4. **False-Premise Queries & Unbounded Tool Retry Loops:**
   Leading user premises (e.g., claiming maternity is covered after 2 years) caused the agent to search only for payout caps instead of verifying exclusions; meanwhile, unconstrained retry instructions risked repeated tool calls on out-of-scope questions.

---

## 4. Zero-Hardcoding Fixes Implemented

All fixes address structural retrieval, calibration, and agent control behavior with zero domain-specific synonym maps or hardcoded policy terms:

1. **Per-Query Scoring & Scale-Invariant RRF Fusion ([insurance_assistant/reranker.py](../insurance_assistant/reranker.py)):**
   - `rerank_documents()` accepts `str | list[str]` and scores each query independently via `_score_single_query()`.
   - `_rank_candidates_across_queries()` fuses rankings across query variants using Reciprocal Rank Fusion:
     $$\text{score}(c) = \max_{q}(\text{rr}_q(c)) + 0.25 \cdot \frac{1}{|Q|}\sum_{q}\text{rr}_q(c), \quad \text{rr}_q(c) = \frac{1}{5 + \text{rank}_q(c)}$$
   - Initial Cloudflare implementation expanded multi-query pooling to `max(config.top_n_candidates, 45)` with `max_per_section=5`; subsequent Dec 17 refinement removes the candidate cap entirely (`candidates = documents`) and tightens `max_per_section=3`.
2. **Typed Multi-Query Tool Arguments & Retry Resilience ([insurance_assistant/tools.py](../insurance_assistant/tools.py)):**
   - Passes `queries` directly to `rerank_documents(queries, unique_chunks, top_k=config.top_k_results)` without string concatenation.
   - Replaces generic `alternate_queries` with typed query roles (`primary_query`, `restriction_query`, `synonym_query`) and wraps retriever calls in `_invoke_with_retry()`.
3. **Contract Interpretation Rules, 2-Level Chunking & Loop Guard ([insurance_assistant/config.py](../insurance_assistant/config.py), [insurance_assistant/splitter.py](../insurance_assistant/splitter.py), [insurance_assistant/agent.py](../insurance_assistant/agent.py)):**
   - Updated `system_prompt` Rules 1–6 to strictly domain-agnostic rules (including Precedence & Scoping, Ceiling/Floor Calculations, and Search Strategy).
   - Added 2-level hierarchical `[CLAUSE: ...]` breadcrumbs (`splitter.py`) and `ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue")` (`agent.py`).

---

## 5. Verified Post-Fix Benchmark (`policyscan-eval-2f01bdfa`, Dec 17)

Following the Dec 16 evaluation (`policyscan-eval-59541390`, which lifted `groundedness` to **98.0%** and `retrieval_relevance` to **97.9%**) and the Dec 17 correctness upgrades (typed query roles, uncapped multi-query reranking, `max_per_section=3`), the full 50-case RAG Triad benchmark (`logs/2026-12-17/run_20261217_195856.log`, 197/197 feedback records) achieved:

| Metric | Score | Delta vs Dec 6 (`2751344f`) |
| :--- | :---: | :---: |
| **Answer Relevance** | **100.0% (50/50)** | Maintained |
| **Factual Correctness** | **92.0% (46/50)** | **+2.0%** (vs 90.0%; +6.0% vs Dec 16's 86.0%) |
| **Context Groundedness** | **98.0% (49/50)** | **+12.0%** |
| **Retrieval Relevance** | **97.9% (46/47)** | **+4.3%** |
