import time
from langchain.tools import tool
from insurance_assistant import config
from insurance_assistant.reranker import rerank_documents
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)


def _build_search_queries(
    primary_query: str,
    restriction_query: str | None = None,
    synonym_query: str | None = None,
) -> list[str]:
    """Build a deduplicated list of queries across primary, restriction, and synonym angles."""
    queries: list[str] = []
    seen: set[str] = set()

    for q in (primary_query, restriction_query, synonym_query):
        cleaned = (q or "").strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            queries.append(cleaned)

    return queries


def _interleave_and_deduplicate(result_lists: list[list]) -> list:
    """Interleave ranked results round-robin across queries and deduplicate by page_content."""
    seen: set[str] = set()
    unique_chunks: list = []
    max_len = max((len(lst) for lst in result_lists), default=0)

    for idx in range(max_len):
        for lst in result_lists:
            if idx < len(lst):
                chunk = lst[idx]
                if chunk.page_content not in seen:
                    seen.add(chunk.page_content)
                    unique_chunks.append(chunk)
    return unique_chunks


def _invoke_with_retry(retriever, query: str, max_attempts: int = 3) -> list:
    """Invoke retriever with short backoff on transient network or DNS failures."""
    for attempt in range(1, max_attempts + 1):
        try:
            return retriever.invoke(query)
        except Exception as e:
            if attempt == max_attempts:
                raise
            wait_sec = attempt * 1.5
            logger.warning(
                "Retriever error on query '%s' (attempt %d/%d): %s. Retrying in %.1fs...",
                query,
                attempt,
                max_attempts,
                e,
                wait_sec,
            )
            time.sleep(wait_sec)
    return []


def create_search_tool(retriever):
    """Create and return a policy search tool configured with multi-query retrieval and neural re-ranking."""
    logger.info("Creating policy search tool")

    @tool
    def search_insurance_policy(
        primary_query: str,
        restriction_query: str | None = None,
        synonym_query: str | None = None,
    ) -> str:
        """Search the policy documents across affirmative, restrictive, and synonym angles.

        Args:
            primary_query: Direct search query for the user's core subject and question.
            restriction_query: Concise query pairing the core subject with restriction,
                exception, exclusion, or limitation concepts to verify what overrides or
                disqualifies `primary_query`—omit unverified user premises or timeframes.
            synonym_query: Concise query translating the core concept into distinct formal,
                legal, or technical terms with completely different word roots—never repeat
                key terms or morphological variants from `primary_query`, and never inherit
                unverified user assumptions. On a follow-up search after an initial miss,
                replace unfound terms across all query parameters with distinct synonyms.
        """
        queries = _build_search_queries(primary_query, restriction_query, synonym_query)
        logger.info("Executing policy search with %d query variant(s): %s", len(queries), queries)

        result_lists = []
        for q in queries:
            chunks = _invoke_with_retry(retriever, q)
            if chunks:
                result_lists.append(chunks)

        unique_chunks = _interleave_and_deduplicate(result_lists)
        logger.info("Retrieved %d unique candidate chunk(s) across %d query variant(s)", len(unique_chunks), len(queries))

        if not unique_chunks:
            return "No relevant policy clauses or coverage details found in the policy documents."

        if config.ENABLE_RERANKING:
            unique_chunks = rerank_documents(queries, unique_chunks, top_k=config.top_k_results)
            logger.info("Filtered to %d re-ranked chunk(s)", len(unique_chunks))
        else:
            unique_chunks = unique_chunks[:config.top_k_results]

        return "\n\n".join(chunk.page_content for chunk in unique_chunks)

    return search_insurance_policy
