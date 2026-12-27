import argparse
import hashlib
import json
from pathlib import Path

import chromadb
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from ..config import EMBEDDING_MODEL, EMBEDDING_REVISION, VECTOR_STORE_DIR
from .chunking import load_chunks


COLLECTION_NAME = "finbase_policies"
BATCH_SIZE = 64


def load_embedding_model(*, local_files_only: bool = False) -> SentenceTransformer:
    return SentenceTransformer(
        EMBEDDING_MODEL,
        revision=EMBEDDING_REVISION,
        local_files_only=local_files_only,
    )


def chunk_id(chunk: Document) -> str:
    record = json.dumps(
        {"content": chunk.page_content, "metadata": chunk.metadata},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(record.encode("utf-8")).hexdigest()


def build_index(
    store_dir: Path = VECTOR_STORE_DIR, *, local_files_only: bool = False
) -> int:
    """Embed new chunks, keep existing vectors, and remove superseded chunks."""
    chunks = {chunk_id(chunk): chunk for chunk in load_chunks()}
    client = chromadb.PersistentClient(path=str(store_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION},
    )
    metadata = collection.metadata or {}
    if (
        metadata.get("embedding_model") != EMBEDDING_MODEL
        or metadata.get("revision") != EMBEDDING_REVISION
    ):
        raise ValueError("The index uses a different embedding revision. Use a new index directory.")

    existing_ids = set(collection.get(include=[])["ids"])
    new_ids = sorted(chunks.keys() - existing_ids)
    if new_ids:
        encoder = load_embedding_model(local_files_only=local_files_only)
    for start in range(0, len(new_ids), BATCH_SIZE):
        ids = new_ids[start : start + BATCH_SIZE]
        batch = [chunks[identifier] for identifier in ids]
        texts = [chunk.page_content for chunk in batch]
        vectors = encoder.encode_document(texts, normalize_embeddings=True)
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
        )

    stale_ids = sorted(existing_ids - chunks.keys())
    for start in range(0, len(stale_ids), BATCH_SIZE):
        collection.delete(ids=stale_ids[start : start + BATCH_SIZE])
    return collection.count()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the FinBase policy vector index.")
    parser.add_argument("--store-dir", type=Path, default=VECTOR_STORE_DIR)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    count = build_index(args.store_dir, local_files_only=args.local_files_only)
    print(f"Indexed {count} chunks in {args.store_dir.resolve()}")
