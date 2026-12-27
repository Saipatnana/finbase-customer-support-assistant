import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
VECTOR_STORE_DIR = Path(
    os.environ.get("FINBASE_VECTOR_STORE_DIR", BACKEND_DIR / "vector_store")
).resolve()
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COLLECTION_NAME = "finbase_policies_onnx_v1"
