import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from ..config import BACKEND_DIR, EMBEDDING_MODEL, EMBEDDING_REVISION


MODEL_FILE = "onnx/model_quint8_avx2.onnx"
MODEL_DIR = BACKEND_DIR / "embedding_assets"


class PolicyEncoder:
    def __init__(self, *, local_files_only: bool = False):
        def model_file(name: str) -> str:
            return hf_hub_download(
                EMBEDDING_MODEL,
                filename=name,
                revision=EMBEDDING_REVISION,
                local_dir=MODEL_DIR,
                local_files_only=local_files_only,
            )

        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_file(MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {input_.name for input_ in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.array([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.array([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([token.type_ids for token in tokens], dtype=np.int64),
        }
        hidden = self.session.run(
            ["last_hidden_state"], {name: inputs[name] for name in self.input_names}
        )[0]
        pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
