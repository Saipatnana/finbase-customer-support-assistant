
import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"


DOCUMENT_CATEGORIES = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

# PyMuPDF can identify the first data row on a continuation page as a header.
TABLE_DATA_VALUE = re.compile(
    r"^(?:[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*-\d+|[I₹]?\d[\d,.]*(?:%|\s|$))"
)


def discover_documents() -> list[Path]:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory not found: {DATA_DIR}"
        )

    files = sorted(
        file
        for file in DATA_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".pdf"
    )

    if not files:
        raise ValueError("No PDF documents found.")

    return files


def load_pdf(
    file_path: Path,
    category: str | None = None,
    *,
    include_tables: bool = False,
) -> list[Document]:

    documents = []

    resolved_category = (
        category
        or DOCUMENT_CATEGORIES.get(
            file_path.name.lower(), "unknown"
        )
    )

    with pymupdf.open(file_path) as pdf:

        if pdf.needs_pass:
            raise ValueError(
                f"Password-protected PDF: {file_path.name}"
            )

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text", sort=True)

            if not text.strip():
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": page_number,
                    "category": resolved_category,
                    "document_type": "pdf",
                    "total_pages": len(pdf),
                },
            )

            documents.append(document)

            if include_tables:
                drawings = page.get_drawings()
                if not drawings:
                    continue
                tables = page.find_tables(paths=drawings).tables
                for table_number, table in enumerate(tables, start=1):
                    header = table.header
                    headings = header.names
                    rows = table.extract()
                    if not header.external and any(
                        TABLE_DATA_VALUE.match(heading.strip())
                        for heading in headings
                        if heading
                    ):
                        headings = [None] * table.col_count
                    elif not header.external:
                        rows = rows[1:]
                    for row_number, row in enumerate(rows, start=1):
                        fields = [
                            f"{heading or f'Column {column}'}: {' '.join(value.split())}"
                            for column, (heading, value) in enumerate(
                                zip(headings, row, strict=True), start=1
                            )
                            if value and value.strip()
                        ]
                        if fields:
                            documents.append(
                                Document(
                                    page_content="\n".join(fields),
                                    metadata={
                                        **document.metadata,
                                        "table": table_number,
                                        "table_row": row_number,
                                    },
                                )
                            )

    if not documents:
        raise ValueError(
            f"No extractable text in {file_path.name}"
        )

    return documents


def load_documents() -> list[Document]:

    documents = []
    files = discover_documents()

    print(f"Discovered {len(files)} PDF files.\n")

    for file_path in files:

        pdf_documents = load_pdf(file_path)

        documents.extend(pdf_documents)

        print(
            f"Loaded {file_path.name}: "
            f"{len(pdf_documents)} non-empty pages"
        )

    return documents


if __name__ == "__main__":

    documents = load_documents()

    print("\nTotal page records:", len(documents))

    print(
        "Total extracted characters:",
        sum(len(doc.page_content) for doc in documents),
    )

    displayed_sources = set()

    for document in documents:

        source = document.metadata["source"]

        if source in displayed_sources:
            continue

        displayed_sources.add(source)

        print("\n" + "=" * 60)
        print("Metadata:", document.metadata)
        print("\nExtracted text:")
        print(document.page_content[:1500])
