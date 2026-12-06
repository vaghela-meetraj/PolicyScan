"""Neural Cross-Encoder Re-ranker module using Cloudflare Workers AI."""

import httpx
from insurance_assistant import config
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)


def _score_single_query(
    rerank_url: str,
    headers: dict[str, str],
    query: str,
    contexts: list[dict[str, str]],
) -> list[float] | None:
    """Return raw cross-encoder scores aligned with `contexts` for one query, or None on error."""
    payload = {
        "query": query,
        "contexts": contexts,
        "top_k": len(contexts),
    }
    response = httpx.post(
        rerank_url,
        headers=headers,
        json=payload,
        timeout=15.0,
    )
    if response.status_code != 200:
        logger.warning(
            "Cloudflare Reranker API returned status %d (%s) for query '%s'",
            response.status_code,
            response.text,
            query,
        )
        return None

    results = response.json().get("result", {}).get("response", [])
    scores = [0.0] * len(contexts)
    for item in results:
        idx = item.get("id", item.get("index"))
        if idx is not None and 0 <= idx < len(contexts):
            scores[idx] = float(item.get("score", 0.0))
    return scores


def _rank_candidates_across_queries(score_lists: list[list[float]], rrf_k: float = 5.0) -> list[tuple[int, float]]:
    """Fuse per-query cross-encoder rankings with scale-invariant reciprocal rank scoring."""
    n = len(score_lists[0])
    per_cand_rr: list[list[float]] = [[] for _ in range(n)]

    for scores in score_lists:
        ordered = sorted(range(n), key=lambda i: scores[i], reverse=True)
        for rank, idx in enumerate(ordered, start=1):
            per_cand_rr[idx].append(1.0 / (rrf_k + rank))

    fused = [
        (idx, max(rrs) + 0.25 * (sum(rrs) / len(rrs)))
        for idx, rrs in enumerate(per_cand_rr)
    ]
    fused.sort(key=lambda pair: pair[1], reverse=True)
    return fused


def rerank_documents(
    query: str | list[str],
    documents: list,
    top_k: int = config.top_k_results,
    max_per_section: int = 5,
) -> list:
    """Rerank a list of LangChain Document objects using Cloudflare Workers AI Cross-Encoder with section diversity."""
    if not documents:
        return []

    if not config.ENABLE_RERANKING:
        logger.info("Re-ranking is disabled; returning top %d candidate(s)", top_k)
        return documents[:top_k]

    if not config.CLOUDFLARE_ACCOUNT_ID or not config.CLOUDFLARE_API_TOKEN:
        logger.warning(
            "Cloudflare credentials are not set; bypassing re-ranking and returning top %d candidate(s)",
            top_k,
        )
        return documents[:top_k]

    queries = [query] if isinstance(query, str) else [q.strip() for q in query if q and q.strip()]
    if not queries:
        return documents[:top_k]

    # Retain deep multi-query interleaved candidates (up to 45) so clinical/legal synonym hits are not truncated
    candidate_limit = max(config.top_n_candidates, 45) if len(queries) > 1 else config.top_n_candidates
    candidates = documents[:candidate_limit]
    rerank_url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{config.reranker_model_name}"
    )
    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    # Send full chunk text to the cross-encoder so clauses near chunk boundaries are never truncated
    contexts = [{"text": doc.page_content} for doc in candidates]

    logger.info(
        "Re-ranking %d candidate chunk(s) across %d query variant(s) using %s (target top_k=%d, max_per_section=%d)",
        len(candidates),
        len(queries),
        config.reranker_model_name,
        top_k,
        max_per_section,
    )

    try:
        score_lists = []
        for q in queries:
            q_scores = _score_single_query(rerank_url, headers, q, contexts)
            if q_scores is not None:
                score_lists.append(q_scores)

        if not score_lists:
            return documents[:top_k]

        ranked_pairs = (
            sorted(enumerate(score_lists[0]), key=lambda pair: pair[1], reverse=True)
            if len(score_lists) == 1
            else _rank_candidates_across_queries(score_lists)
        )

        # Apply Section Diversity to prevent single-table crowding (e.g. Day Care Annexure)
        selected = []
        deferred = []
        section_counts = {}

        for idx, score in ranked_pairs:
            doc = candidates[idx]
            doc.metadata["relevance_score"] = score
            sec = doc.metadata.get("section", "DEFAULT")
            count = section_counts.get(sec, 0)
            if count < max_per_section:
                selected.append(doc)
                section_counts[sec] = count + 1
            else:
                deferred.append(doc)
            if len(selected) == top_k:
                break

        # If top_k not yet reached, fill remaining slots from deferred candidates
        if len(selected) < top_k and deferred:
            selected.extend(deferred[: top_k - len(selected)])

        logger.info("Successfully re-ranked and selected top %d diverse chunk(s)", len(selected))
        return selected
    except Exception as e:
        logger.warning("Error during neural re-ranking (%s); falling back to raw candidates", e)
        return documents[:top_k]
