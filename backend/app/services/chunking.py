import re
from collections import Counter
from collections.abc import Iterable, Iterator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_loader import discover_documents, load_pdf


HEADING = re.compile(r"^(?:Section\s+\d+\b|\d+(?:\.\d+)+\s+[A-Z]|\d+\.\s+[A-Z])")
FAQ = re.compile(r"^(Q\d+)\s*:")
SECTION_REFERENCE = re.compile(r"\bSection\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
CLAUSE_REFERENCE = re.compile(r"\bClause\s+([A-Z][A-Z0-9-]*-\d+)\b")


def split_policy_blocks(
    text: str, section: str
) -> Iterator[tuple[str, str, str]]:
    """Keep each heading and FAQ with the lines that follow it."""
    lines = []
    faq_id = ""
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        faq_match = FAQ.match(line)
        is_heading = HEADING.match(line)
        if faq_match or is_heading:
            if lines:
                yield "\n".join(lines).strip(), section, faq_id
            lines = [line]
            faq_id = faq_match.group(1) if faq_match else ""
            if is_heading:
                section = line
        elif line or lines:
            lines.append(line)
    if lines:
        yield "\n".join(lines).strip(), section, faq_id


def chunk_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> Iterator[Document]:
    """Chunk PDF pages in source order while retaining citation metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    sections_by_source = {}
    for document in documents:
        source = document.metadata["source"]
        if "table_row" in document.metadata:
            yield document
            continue

        blocks = split_policy_blocks(
            document.page_content, sections_by_source.get(source, "")
        )
        chunk_number = 0
        for text, section, faq_id in blocks:
            if not text:
                continue
            sections_by_source[source] = section
            metadata = dict(document.metadata)
            if section:
                metadata["section"] = section
            if faq_id:
                metadata["faq_id"] = faq_id
                reference = SECTION_REFERENCE.search(text)
                if reference:
                    metadata["section"] = reference.group()
                clause = CLAUSE_REFERENCE.search(text)
                if clause:
                    metadata["policy_clause"] = clause.group(1)

            # Keep FAQ questions identifiable when a long answer takes several chunks.
            question = text.splitlines()[0] if faq_id else ""
            for chunk in splitter.split_text(text):
                chunk_number += 1
                if question and not chunk.startswith(question):
                    chunk = f"{question}\n{chunk}"
                yield Document(
                    page_content=chunk,
                    metadata={**metadata, "page_chunk": chunk_number},
                )


def load_chunks() -> Iterator[Document]:
    pages_and_tables = (
        document
        for path in discover_documents()
        for document in load_pdf(path, include_tables=True)
    )
    yield from chunk_documents(pages_and_tables)


if __name__ == "__main__":
    counts = Counter()
    table_counts = Counter()
    for chunk in load_chunks():
        source = chunk.metadata["source"]
        counts[source] += 1
        if "table_row" in chunk.metadata:
            table_counts[source] += 1

    for source, count in counts.items():
        print(f"{source}: {count} chunks ({table_counts[source]} table rows)")
