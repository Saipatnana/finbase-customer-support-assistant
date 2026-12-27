from pathlib import Path

import chromadb
from langchain_core.documents import Document

from ..config import EMBEDDING_MODEL, EMBEDDING_REVISION, VECTOR_STORE_DIR
from .vector_store import COLLECTION_NAME, load_embedding_model


class PolicyRetriever:
    def __init__(
        self,
        store_dir: Path = VECTOR_STORE_DIR,
        *,
        local_files_only: bool = False,
    ):
        if not (store_dir / "chroma.sqlite3").is_file():
            raise FileNotFoundError(f"Build the FinBase index first: {store_dir}")
        client = chromadb.PersistentClient(path=str(store_dir))
        self.collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
        metadata = self.collection.metadata or {}
        if (
            metadata.get("embedding_model") != EMBEDDING_MODEL
            or metadata.get("revision") != EMBEDDING_REVISION
        ):
            raise ValueError("The FinBase index was built with a different embedding model.")
        self.encoder = load_embedding_model(local_files_only=local_files_only)

    def search(self, question: str, *, top_k: int = 5) -> list[tuple[Document, float]]:
        """Return ranked source chunks and their cosine distances (smaller is closer)."""
        question = question.strip()
        if not question:
            raise ValueError("Enter a question to search the policy index.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if not self.collection.count():
            return []
        query_vectors = self.encoder.encode_query([question], normalize_embeddings=True)
        results = self.collection.query(
            query_embeddings=query_vectors,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            (Document(id=identifier, page_content=text, metadata=metadata), distance)
            for identifier, text, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                strict=True,
            )
        ]
