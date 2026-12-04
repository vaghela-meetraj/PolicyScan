import re
from collections import Counter
from langchain_community.document_loaders import TextLoader
from insurance_assistant import config
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)


def clean_repeated_headers(text: str, min_repeats: int = 8) -> str:
    """Strip repeated page headers/footers (keeping first occurrence) while preserving fused clause text."""
    lines = text.splitlines()
    norm_counts = Counter(
        " ".join(line.split())
        for line in lines
        if len(" ".join(line.split())) >= 15
    )
    repeated = {line for line, count in norm_counts.items() if count >= min_repeats}
    if not repeated:
        return text

    repeated_sorted = sorted(repeated, key=len, reverse=True)
    seen_first = set()
    cleaned_lines = []

    for raw_line in lines:
        norm = " ".join(raw_line.split())
        if norm in repeated:
            if norm not in seen_first:
                seen_first.add(norm)
                cleaned_lines.append(raw_line)
            continue

        # Handle cases where a repeated banner was fused onto the start of a real clause line
        matched_prefix = next(
            (rep for rep in repeated_sorted if norm.startswith(rep + " ")),
            None,
        )
        if matched_prefix:
            pattern = (
                r"^\s*"
                + r"\s+".join(re.escape(tok) for tok in matched_prefix.split())
                + r"\s*"
            )
            remainder = re.sub(pattern, "", raw_line, count=1)
            if remainder.strip():
                cleaned_lines.append(remainder)
            continue

        cleaned_lines.append(raw_line.rstrip())

    # Collapse whitespace-only lines and excessive blank lines left by removed banners
    normalized_lines = [line if line.strip() else "" for line in cleaned_lines]
    result = "\n".join(normalized_lines)
    return re.sub(r"\n{3,}", "\n\n", result)


def load_document(file_path: str = config.data_path):
    """Load a .txt file, strip repeated page banners, and return LangChain Documents."""
    logger.info("Loading Documents from : %s", file_path)
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    for doc in documents:
        raw_len = len(doc.page_content)
        doc.page_content = clean_repeated_headers(doc.page_content)
        removed = raw_len - len(doc.page_content)
        if removed > 0:
            logger.info(
                "Stripped %d characters of repeated page header/footer boilerplate (%d -> %d chars)",
                removed,
                raw_len,
                len(doc.page_content),
            )
    logger.info("Loaded %d documents", len(documents))
    return documents