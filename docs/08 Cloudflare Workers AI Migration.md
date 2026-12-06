# Cloudflare Workers AI Migration & Multi-Query Reranking Fixes

This document specifies the migration of PolicyScan's embedding and neural re-ranking subsystems from Jina AI to **Cloudflare Workers AI**, the diagnostics from the post-migration benchmark run (`policyscan-eval-2751344f`), and the zero-hardcoding retrieval and agent loop-guard fixes applied afterward.

---

## 1. Architecture Migration Summary

Previously, PolicyScan routed LLM inference through **Cloudflare AI Gateway** while relying on **Jina AI** (`JINA_API_KEY`) for dense embeddings and cross-encoder re-ranking. Consolidating embeddings and re-ranking onto Cloudflare Workers AI eliminates the separate Jina API key/quota dependency under a single Cloudflare account (`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`).

| Subsystem | Before (Jina AI) | After (Cloudflare Workers AI) | Module |
| :--- | :--- | :--- | :--- |
| **Embeddings Model** | `jina-embeddings-v2-base-en` | `@cf/baai/bge-base-en-v1.5` (768d) | `insurance_assistant/embeddings.py` (`CloudflareWorkersAIEmbeddings`) |
| **Qdrant Collection** | `Insurance_AssistantD2` | `Insurance_AssistantD2_cf` (115 chunks) | `insurance_assistant/config.py` |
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

1. **Per-Query Scoring & Scale-Invariant RRF Fusion ([insurance_assistant/reranker.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/reranker.py)):**
   - `rerank_documents()` accepts `str | list[str]` and scores each query independently via `_score_single_query()`.
   - `_rank_candidates_across_queries()` fuses rankings across query variants using Reciprocal Rank Fusion:
     $$\text{score}(c) = \max_{q}(\text{rr}_q(c)) + 0.25 \cdot \frac{1}{|Q|}\sum_{q}\text{rr}_q(c), \quad \text{rr}_q(c) = \frac{1}{5 + \text{rank}_q(c)}$$
   - Multi-query searches expand the pre-rerank pool depth to `candidate_limit = max(config.top_n_candidates, 45)` while retaining `max_per_section=5` section diversity.
2. **Clean Query List Passing & Guidance ([insurance_assistant/tools.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/tools.py)):**
   - Passes `queries` directly to `rerank_documents(queries, unique_chunks, top_k=config.top_k_results)` without string concatenation.
   - Instructs `alternate_queries` to avoid repeating key words from `question` and avoid inheriting unverified assumptions.
3. **Exclusion Verification & Tool-Call Loop Guard ([insurance_assistant/config.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/config.py), [insurance_assistant/agent.py](file:///Users/divyaraulji/meetraj/PolicyScan/insurance_assistant/agent.py)):**
   - Updated `system_prompt` Rule 2 (`Exclusion Precedence`) to verify applicable exclusions rather than relying on the user's stated premise, and Rule 5 (`Negative Scope & Refusals`) to stop retrying and decline clearly when information is absent.
   - Added `ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue")` in `create_insurance_agent()` so the agent performs at most 2 policy searches per turn.
