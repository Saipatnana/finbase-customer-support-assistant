import pymupdf

from document_loader import discover_documents


def inspect_tables():
    for file_path in discover_documents():

        print(f"\n{'=' * 60}")
        print(f"Document: {file_path.name}")

        total_tables = 0

        with pymupdf.open(file_path) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                tables = page.find_tables().tables

                if not tables:
                    continue

                total_tables += len(tables)

                print(
                    f"\nPage {page_number}: "
                    f"{len(tables)} tables found"
                )

                for index, table in enumerate(tables, start=1):

                    print(f"\nTable {index}")
                    print("Rows:", table.row_count)
                    print("Columns:", table.col_count)

                    for row in table.extract()[:5]:
                        print(row)

        print(f"\nTotal detected tables: {total_tables}")


if __name__ == "__main__":
    inspect_tables()