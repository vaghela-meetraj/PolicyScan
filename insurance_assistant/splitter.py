import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from insurance_assistant import config
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)

# Generalized regex pattern matching structural section boundaries in contracts and legal documents
SECTION_HEADER_PATTERN = re.compile(
    r'(?m)^[ \t]*(?:'
    r'#{1,6}\s+[^\n]+|'  # Markdown headings (# Title, ## Subtitle)
    r'(?:Section|Article|Part|Chapter|Clause)\s+[0-9IVXLCDM]+[.:\s\t]+[^\n]+|'  # Formal structural markers (Section 1, Article II)
    r'[0-9]+\.\s+[A-Z\s/&\-]{4,60}[ \t]*$|'  # Numbered ALL-CAPS major section headers (e.g. 1. TERMS OF COVER)
    r'(?:[A-Z][A-Z\s/&\-]{3,50}[A-Z]|General Conditions)[ \t]*$|'  # Standalone uppercase section titles (DEFINITIONS, EXCLUSIONS, etc.)
    r'[a-z]\)\s+[^\n.:]+:|'  # Colon-terminated lettered subsections of any title length (e.g. t) Payment of Claims in case of death during hospitalisation:)
    r'[a-z]\)\s+[A-Za-z0-9/&\-]+(?:\s+[A-Za-z0-9/&\-]+){0,5}[ \t]*$|'  # Standalone short lettered subsection headings (e.g. a) Due Care)
    r'(?:Annexure|Schedule|Appendix|Exhibit)\s+[A-Za-z0-9\s\-]+'  # Annexures, Schedules, Appendices
    r')'
)


# Pattern matching numbered clauses/sub-clauses at the start of a line (e.g., "4. Exclusions applicable...")
CLAUSE_HEADER_PATTERN = re.compile(r'(?m)^(\d+\.\s+[^\n]+)')


def _format_clause_breadcrumb(sec_text: str, chunk_text: str, start_idx: int) -> str:
    """Return a compact '[CLAUSE: ...]' prefix when a chunk starts mid-way through a numbered clause."""
    if start_idx <= 0 or re.match(r'^\d+\.\s', chunk_text.lstrip()):
        return ""

    active_header = ""
    for match in CLAUSE_HEADER_PATTERN.finditer(sec_text):
        if match.start() < start_idx:
            active_header = " ".join(match.group(1).split())
        else:
            break

    if not active_header:
        return ""

    if len(active_header) > 120:
        active_header = active_header[:117].rsplit(" ", 1)[0] + "..."
    return f"[CLAUSE: {active_header}]\n"


def split_into_chunks(documents: list) -> list:
    """
    Split documents into chunks using header-aware structural sectioning.
    
    Identifies document section boundaries and prepends hierarchical section
    context ([SECTION: <SECTION_NAME>]) — plus active numbered clause breadcrumbs
    ([CLAUSE: ...]) when a long numbered clause spans multiple chunks — to prevent
    context inversion and cross-clause waiver bleed.
    """
    logger.info(
        "Splitting %d document(s) with Header-Aware Chunking (size=%d, overlap=%d)",
        len(documents),
        config.chunk_size,
        config.chunk_overlap,
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=[r"\n(?=\d+\.\s)", "\n\n", r"\n(?=[•])", "\n", " ", ""],
        is_separator_regex=True,
        add_start_index=True,
    )

    all_chunks = []

    for doc in documents:
        text = doc.page_content
        matches = list(SECTION_HEADER_PATTERN.finditer(text))

        # Fallback to standard recursive splitting if no structural headers are detected
        if not matches:
            chunks = text_splitter.split_documents([doc])
            all_chunks.extend(chunks)
            continue

        prev_end = 0
        prev_title = "PREAMBLE"
        sections = []

        for m in matches:
            start = m.start()
            content = text[prev_end:start].strip()
            if content:
                sections.append((prev_title, content))
            prev_title = m.group(0).strip().split("\n")[0].strip().rstrip(":")
            prev_end = m.end()

        trailing_content = text[prev_end:].strip()
        if trailing_content:
            sections.append((prev_title, trailing_content))

        for sec_title, sec_text in sections:
            sec_doc = Document(
                page_content=sec_text,
                metadata={**doc.metadata, "section": sec_title},
            )
            sub_chunks = text_splitter.split_documents([sec_doc])
            for sc in sub_chunks:
                start_idx = sc.metadata.pop("start_index", -1)
                clause_prefix = _format_clause_breadcrumb(sec_text, sc.page_content, start_idx)
                sc.page_content = f"[SECTION: {sec_title}]\n{clause_prefix}" + sc.page_content
                all_chunks.append(sc)

    logger.info("Created %d header-aware chunks across document(s)", len(all_chunks))
    return all_chunks
