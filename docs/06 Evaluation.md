# Automated Quality Evaluation & Error Analysis

This document provides a technical specification of the automated LLM-as-a-judge evaluation suite, rate-limit engineering, and empirical test results for PolicyScan.

---

## 1. Executive Summary

Evaluation in production RAG systems differs fundamentally from basic execution tracing. While tracing records inputs, outputs, and latencies of live requests, automated evaluation measures factual answer quality, source fidelity, and refusal compliance against a standardized benchmark of ground-truth test cases.

PolicyScan implements a dual-evaluator architecture powered by `openevals` and LangSmith. An independent evaluation model (`gemini-3.1-flash-lite`) acts as an objective judge to evaluate agent responses on two core axes:
1. **Factual Correctness (`CORRECTNESS_PROMPT`)**: Does the synthesized answer agree with authoritative insurance policy terms?
2. **Context Groundedness (`RAG_GROUNDEDNESS_PROMPT`)**: Is every factual claim substantiated directly by the retrieved context chunks (zero hallucination)?

```mermaid
flowchart TD
    Dataset["LangSmith Dataset<br/>insurance-policy-qna (35 Examples)"] --> Target["Target Function (target)"]
    
    subgraph AgentPipeline ["PolicyScan RAG Pipeline"]
        Target --> InputGuard["Input Guardrail<br/>openai/gpt-oss-safeguard-20b"]
        InputGuard --> Qdrant["Stage 1: Qdrant Cloud + BM25<br/>Hybrid Candidate Pool"]
        Qdrant --> Rerank["Stage 2: Cloudflare Workers AI<br/>@cf/baai/bge-reranker-base (Top K = 8)"]
        Rerank --> LLMGen["Cloudflare Gateway / Groq<br/>openai/gpt-oss-120b"]
        LLMGen --> OutputGuard["Output Guardrail<br/>openai/gpt-oss-safeguard-20b"]
    end
    
    OutputGuard --> ContextCapture["Capture Answer + Retrieved Context"]
    
    subgraph DualEvaluators ["LLM-as-a-Judge (Gemini 3.1 Flash Lite)"]
        ContextCapture --> CorrectnessEval["Correctness Judge<br/>Compares Answer vs. Ground Truth"]
        ContextCapture --> GroundednessEval["Groundedness Judge<br/>Compares Answer vs. Retrieved Context"]
    end
    
    CorrectnessEval --> LangSmithLog["LangSmith Experiment Telemetry<br/>Scores (0/1), Rationales, Latency"]
    GroundednessEval --> LangSmithLog
```

---

## 2. Dual Evaluator Formulation

The evaluation suite utilizes two specialized evaluation prompts from `openevals`:

| Metric | Feedback Key | Inputs Evaluated | Target Criteria | Output Format |
| :--- | :--- | :--- | :--- | :--- |
| **Correctness** | `correctness` | Question, Ground Truth Answer, Generated Answer | Factual alignment of numerical caps, sub-limits, waiting periods, and conditions. Conversational variations are permitted. | Binary Score (`1.0` / `0.0`) + Written Rationale |
| **Groundedness** | `groundedness` | Retrieved Context Chunks, Generated Answer | Strict verification that all claims originate from retrieved text. Penalizes invented sub-limits or ungrounded statements. | Binary Score (`1.0` / `0.0`) + Written Rationale |

---

## 3. Rate-Limit Engineering & Quota Management

Running automated evaluations across 35 test cases back-to-back introduces acute risk of API rate limiting across multi-model infrastructures. PolicyScan implements a proactive pacing and exponential backoff retry architecture:

### Active Quota Ceilings & Enforced Delays

| Model | Infrastructure | Free-Tier Limits | Pacing Implementation | Enforced Gap |
| :--- | :--- | :--- | :--- | :--- |
| **`openai/gpt-oss-safeguard-20b`** | Cloudflare AI Gateway / Groq | **3 RPM**, 2K TPM, 1K RPD | Global timestamp tracking in `_enforce_guardrail_pacing()` | $\ge 20.5\text{ seconds}$ between calls ($\approx 2.9\text{ RPM}$) |
| **`openai/gpt-oss-120b`** | Cloudflare AI Gateway / Groq | **30 RPM**, **8K TPM**, 1K RPD | Inter-case sleep in `target()` (`EVAL_PACING_DELAY`) | $20.0\text{ seconds}$ sleep ($\approx 2,200\text{ TPM}$) |
| **`gemini-3.1-flash-lite`** | Google AI Studio (OpenAI endpoint) | **15 RPM**, 250K TPD, 500 RPD | Inter-judge sleep in evaluators (`EVAL_JUDGE_DELAY`) | $5.0\text{ seconds}$ sleep ($\approx 2.2\text{ RPM}$) |

### Dynamic Resilience
Every model call is wrapped with an exponential retry backoff:
$$\text{Backoff Time} = 25\text{s} \times \text{attempt} \quad (\text{attempts } 1 \dots 5)$$
If transient network congestion or upstream quota spikes occur, the harness automatically delays and retries without dropping the test run.

---

## 4. Empirical Evaluation Results

An evaluation run was executed across the full 35-case benchmark derived from the master policy contract (`data/policy.txt`):

### Aggregate Performance Scorecard

| Dimension | Metric | Score | Details |
| :--- | :--- | :---: | :--- |
| **Accuracy** | Overall Correctness | **68.6%** | **24 of 35 passed**. Correctly identified benefit caps, room rent limits, AYUSH terms, convalescence benefits, ambulance caps, and waiting periods. |
| **Fidelity** | Overall Groundedness | **74.3%** | **26 of 35 passed**. Faithfully adhered to retrieved context without hallucinating outside figures. |
| **Stability** | Crash / Error Rate | **0.0%** | Zero 429 Rate Limit crashes across all 35 sequential executions. |
| **Execution** | Average Step Latency | $\sim 56\text{s}$ | Dominated by intentional safety sleeps protecting the 3 RPM and 8K TPM quotas. |

---

## 5. Root Cause Error Analysis

Detailed inspection of the 11 incorrect cases reveals four primary architectural failure patterns:

### Failure Mode 1: Context Inversion (Exclusions Misread as Benefits)
- **Manifestation**: In queries regarding mental illness (Case 3), maternity (Case 9), and naturopathy (Case 33), the model claimed the treatments were covered under specific terms.
- **Root Cause**: Fixed character chunking (`chunk_size = 500`) sliced clauses such as `26. Treatment for any mental illness...` into chunks isolated from the parent header `5. MAJOR EXCLUSIONS: We will not pay for...`. Without header context, the LLM interpreted the numbered bullet as an affirmative benefit.

### Failure Mode 2: Dense Retrieval Misses on Micro-Clauses
- **Manifestation**: For territorial jurisdiction in Singapore (Case 22), the model suggested foreign treatment might qualify.
- **Root Cause**: The territorial boundary clause `(p) Geographical Limits: All medical treatment... shall be within India` is a single sentence within a large general conditions section. Pure dense embeddings prioritized broader definitions of "Hospitalisation" and "Surgery", missing the short restriction.

### Failure Mode 3: Incomplete Multi-Hop Details
- **Manifestation**: For the Ahmedabad Ombudsman office (Case 5), the model accurately extracted the street address, telephone, email, and Gujarat jurisdiction, but omitted "Dadra & Nagar Haveli, Daman and Diu".
- **Root Cause**: The judge strictly penalized partial jurisdiction listings.

### Failure Mode 4: Arithmetic & Refusal Groundedness Penalties
- **Manifestation**: For accidental hospitalisation math (Case 7) and non-network co-pay calculations (Case 8), the model's numerical calculations were 100% correct (`Correctness = 1.0`), but the Groundedness evaluator scored `0`.
- **Root Cause**: The Groundedness prompt expects facts to be verbatim present in the source text; intermediate arithmetic steps performed by the model are treated as ungrounded external assertions.

---

## 6. Architecture Roadmap to 90%+ Accuracy

To advance benchmark performance from 68.6% to 90%+, the following architectural upgrades are scheduled:

```mermaid
flowchart LR
    Current["Baseline Architecture<br/>Correctness: 68.6%<br/>Groundedness: 74.3%"] --> Upgrade1["Header-Aware Chunking<br/>Prepend [SECTION: EXCLUSIONS]"]
    Upgrade1 --> Upgrade2["Hybrid Search<br/>Qdrant Dense + BM25 Sparse"]
    Upgrade2 --> Upgrade3["System Prompt Hardening<br/>Explicit Negative Boundary Checking"]
    Upgrade3 --> TargetGoal["Target Milestone<br/>Correctness: >90%<br/>Groundedness: >95%"]
```

1. **Header-Aware Section Chunking**:
   Prepend hierarchical document metadata (e.g. `[SECTION: MAJOR EXCLUSIONS]`) to every chunk during splitting to eliminate context inversion errors.
2. **Hybrid Search (BM25 + Qdrant Dense)**:
   Integrate BM25 sparse keyword matching alongside dense vector retrieval to guarantee retrieval of short keyword clauses (e.g., "Singapore", "scuba diving", "Ombudsman").
3. **Negative Boundary Prompt Directives**:
   Update the system prompt with explicit instructions to verify whether a candidate clause resides under `EXCLUSIONS` before asserting coverage.
4. **Candidate Pool Expansion**:
   Increase candidate retrieval from $N=15$ to $N=20$ for cross-encoder re-ranking to capture adjacent context clauses.

---

## 7. Implemented Production Upgrades & 50-Case Benchmark Results

The planned roadmap was fully implemented, expanding the benchmark from 35 to **50 high-fidelity test cases** and transitioning to the complete 4-metric **RAG Triad** (`answer_relevance`, `groundedness`, `retrieval_relevance`, `correctness`).

### 7.1. Benchmark Performance Progression

| Experiment ID | Scope | Answer Relevance | Context Groundedness | Retrieval Relevance | Factual Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `policyscan-eval-22a910f4` (Baseline) | 35 cases | — | 74.3% (26/35) | — | 68.6% (24/35) |
| `policyscan-eval-1df8ddde` (Header Chunking) | 35 cases | — | 80.0% (28/35) | — | 74.3% (26/35) |
| `policyscan-eval-42f46c4f` (RAG Triad 50 Cases) | 50 cases | 96.0% (48/50) | 82.0% (41/50) | 86.0% (43/50) | 84.0% (42/50) |
| `policyscan-eval-b2fee4cd` (Zero-Cache Subset) | 32 cases | 93.5% (29/31) | 83.9% (26/31) | 74.2% (23/31) | 77.4% (24/31) |
| `policyscan-eval-a4893e1e` (Nov 22 Baseline) | 50 cases | 100.0% (50/50) | 94.0% (47/50) | 84.0% (42/50) | 82.0% (41/50) |
| `policyscan-eval-71edf56b` (Nov 23 Partial) | 50 cases (115/200 scored) | 100.0% (28/28) | 82.8% (24/29) | 82.1% (23/28) | 96.7% (29/30) |
| `policyscan-eval-be74a6a7` (Dec 4 Jina Baseline) | 50 cases | 100.0% (50/50) | 88.0% (44/50) | 90.0% (45/50) [95.7% (45/47) in-policy] | 82.0% (41/50) |
| `policyscan-eval-2751344f` (Dec 6 Cloudflare Migration) | 50 cases | 100.0% (50/50) | 86.0% (43/50) | 93.6% (44/47 in-policy) | 90.0% (45/50) |
| `policyscan-eval-59541390` (Dec 16 Hierarchical + Judge Inputs) | 50 cases | 100.0% (50/50) | 98.0% (49/50) | 97.9% (46/47 in-policy) | 86.0% (43/50) |
| **`policyscan-eval-2f01bdfa` (Dec 17 Typed Queries & Section Diversity)** | **50 cases** | **100.0% (50/50)** | **98.0% (49/50)** | **97.9% (46/47 in-policy)** | **92.0% (46/50)** |

> **Dec 5 Evaluation Scope Update (`78d0e42`):** `retrieval_relevance_evaluator` in `insurance_assistant/evaluation.py` now skips the 3 out-of-scope refusal cases (`in_policy=False`, where `policy.txt` intentionally lacks pricing, competitor comparison, and claim settlement ratio data), scoring `retrieval_relevance` strictly on the **47 answerable in-policy questions**.
>
> **Dec 16–17 Diagnostics & Final Benchmark (`policyscan-eval-2f01bdfa`):**
> 1. **Groundedness (86.0% -> 98.0%, 49/50):** Upgrading `splitter.py` to 2-level hierarchical chunking (`[SECTION: ...]` + `[CLAUSE: ...]`, `add_start_index=True`), adding generic scoping/ceiling rules in `config.py`, and passing `<inputs>` + `<InputHandling>` to the groundedness judge in `evaluation.py` eliminated false-positive penalties on user-supplied numbers and resolved orphan waiver bullets.
> 2. **Retrieval Relevance (93.6% -> 97.9%, 46/47):** Removing the 45-candidate cap (`reranker.py`), scoring all deduplicated multi-query chunks in full per query with RRF fusion, and tightening `max_per_section=3` pushed `retrieval_relevance` to 46/47.
> 3. **Factual Correctness (86.0% -> 92.0%, 46/50):** Replacing generic `alternate_queries` with typed query-role arguments `search_insurance_policy(primary_query, restriction_query, synonym_query)` (`tools.py`), instructing explicit search strategy (Rule 5) in `config.py`, and capping per-section slots at `max_per_section=3` recovered *Tonsillectomy*, *Ahmedabad Ombudsman*, *Inpatient beds*, and *Ayurvedic* limits. The remaining 4 correctness misses stem from two single-search omissions (*Hernia* first-year list, *18-hour IV antibiotics* 24h Hospitalisation definition), one split rollover-cap miss (*Porting 3 years*), and one model temporal self-contradiction (*Diabetes diagnosed yesterday*).

### 7.2. Production Architecture Safeguards
1. **Zero-Cache Verification (`cf-aig-skip-cache: true`)**: Automatically injected during evaluations to guarantee live execution without stale edge cache contamination.
2. **15-Second Gateway Failover**: Client timeout configured on `create_gateway_llm()` to prevent 120-second queue holds during Groq rate limits, enabling instant failover to `backupapi`.
3. **Full-Chunk Per-Query RRF Re-ranking & Clean Ingestion**: Frequency-based repeated page-banner stripping (`min_repeats=8` in `document_loader.py`), 2-level hierarchical clause-aware chunking (`117` chunks in `splitter.py`), normalized BM25 tokenization (`_bm25_tokenize`), per-query `@cf/baai/bge-reranker-base` scoring with scale-invariant RRF fusion across the full deduplicated multi-query pool (`max_per_section=3`, `top_k=8`), typed query roles with retry backoff (`tools.py`), and `ToolCallLimitMiddleware(run_limit=2)` loop protection (`agent.py`).
4. **Generic System Prompt**: 6 domain-agnostic legal interpretation rules (Grounding, Precedence & Scoping, Precision & Completeness, Calculations, Search Strategy, Refusals & Directness) with zero hardcoded test-case bias.


