from langchain.tools import tool
from insurance_assistant import config
from insurance_assistant.reranker import rerank_documents
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)


def _build_search_queries(question: str, alternate_queries: list[str] | None = None) -> list[str]:
    """Build a deduplicated list of queries from the primary question and agent-supplied alternates."""
    queries: list[str] = []
    seen: set[str] = set()

    for q in [question, *(alternate_queries or [])[:2]]:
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


def create_search_tool(retriever):
    """Create and return a policy search tool configured with multi-query retrieval and neural re-ranking."""
    logger.info("Creating policy search tool")

    @tool
    def search_insurance_policy(
        question: str,
        alternate_queries: list[str] | None = None,
    ) -> str:
        """Search the policy documents for relevant clauses, exclusions, waiting periods, and limits.

        Args:
            question: The primary search query reflecting the user's question.
            alternate_queries: Optional 1-2 short alternative search queries using formal contract
                terminology, distinct medical/legal synonyms, or broader governing concepts (such as
                exclusions, waiting periods, or territorial limits) when the user uses colloquial
                phrasing or specific real-world examples.
        """
        queries = _build_search_queries(question, alternate_queries)
        logger.info("Executing policy search with %d query variant(s): %s", len(queries), queries)

        result_lists = []
        for q in queries:
            chunks = retriever.invoke(q)
            if chunks:
                result_lists.append(chunks)

        unique_chunks = _interleave_and_deduplicate(result_lists)
        logger.info("Retrieved %d unique candidate chunk(s) across %d query variant(s)", len(unique_chunks), len(queries))

        if not unique_chunks:
            return "No relevant policy clauses or coverage details found in the policy documents."

        if config.ENABLE_RERANKING:
            rerank_query = question if not alternate_queries else f"{question} ({'; '.join(alternate_queries[:2])})"
            unique_chunks = rerank_documents(rerank_query, unique_chunks, top_k=config.top_k_results)
            logger.info("Filtered to %d re-ranked chunk(s)", len(unique_chunks))
        else:
            unique_chunks = unique_chunks[:config.top_k_results]

        return "\n\n".join(chunk.page_content for chunk in unique_chunks)

    return search_insurance_policy
