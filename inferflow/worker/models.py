"""Model backends. A backend maps a *batch* of inputs to a batch of outputs.

Batching is what makes serving efficient, so the interface is batch-first:

    class MyModel:
        name = "my-model"
        def predict(self, inputs: list[str]) -> list[dict]: ...

Select a backend with MODEL_BACKEND:
  hash-embed   - deterministic numpy text embeddings (default, no downloads)
  mock-llm     - returns canned text so the reliability-scoring path can be exercised
  onnx         - ONNX Runtime model loaded from MODEL_PATH (float input of shape [batch, dim])
  onnx-text    - ONNX Runtime text-embedding model + tokenizer.json in MODEL_PATH directory
  pkg.mod:Cls  - any importable class with the interface above
"""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np


class Model(Protocol):
    name: str

    def predict(self, inputs: list[str]) -> list[dict]: ...


def _tokens(text: str) -> list[str]:
    return text.lower().split()


def hash_vectorize(texts: list[str], dim: int) -> np.ndarray:
    """Hashing-trick bag-of-words -> L2-normalised [len(texts), dim] float32 matrix."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for tok in _tokens(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            mat[row, h % dim] += sign
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashEmbedModel:
    """Deterministic embedding model. One matrix op per batch, so batching has a real effect."""

    name = "hash-embed"

    def __init__(self, dim: int = 256, proj_dim: int = 128) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed=7)
        self.proj = rng.standard_normal((dim, proj_dim)).astype(np.float32) / np.sqrt(dim)

    def predict(self, inputs: list[str]) -> list[dict]:
        emb = hash_vectorize(inputs, self.dim) @ self.proj
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        return [{"embedding": row.round(5).tolist()} for row in emb]


class MockLLM:
    """Stand-in for a text-generation model: returns text so reliability scoring has input."""

    name = "mock-llm"

    def predict(self, inputs: list[str]) -> list[dict]:
        return [{"text": f"Echo: {p}"} for p in inputs]


class OnnxModel:
    """Runs an ONNX model whose single input is float32 [batch, dim] (text is hash-vectorised)."""

    name = "onnx"

    def __init__(self, path: str) -> None:
        import onnxruntime as ort  # imported lazily so the base image stays small

        if not path:
            raise ValueError("MODEL_PATH is required for the onnx backend")
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        dim = inp.shape[-1]
        if not isinstance(dim, int):
            raise ValueError("ONNX model input must have a static last dimension")
        self.dim = dim

    def predict(self, inputs: list[str]) -> list[dict]:
        x = hash_vectorize(inputs, self.dim)
        (out,) = self.session.run(None, {self.input_name: x})
        return [{"output": row.round(5).tolist()} for row in out]


def mean_pool_and_normalize(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Apply attention-mask mean pooling over sequence length and L2-normalise rows."""
    mask = attention_mask[..., None].astype(np.float32)
    summed = (token_embeddings.astype(np.float32) * mask).sum(axis=1)
    counts = np.maximum(mask.sum(axis=1), 1e-9)
    pooled = summed / counts
    norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
    return (pooled / norms).astype(np.float32)


class OnnxTextModel:
    """Runs a transformer ONNX model with tokenizers, mean pooling, and L2 normalisation."""

    name = "onnx-text"

    def __init__(self, path: str, max_length: int = 128) -> None:
        import onnxruntime as ort  # imported lazily so the gateway image stays small
        from tokenizers import Tokenizer

        if not path:
            raise ValueError("MODEL_PATH is required for the onnx-text backend")
        model_dir = Path(path)
        onnx_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {onnx_path}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

        sess_opts = ort.SessionOptions()
        threads_raw = os.getenv("ORT_INTRA_OP_THREADS", "").strip()
        if threads_raw:
            threads = int(threads_raw)
            if threads > 0:
                sess_opts.intra_op_num_threads = threads
                sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.tokenizer.enable_padding(
            pad_id=pad_id if pad_id is not None else 0,
            pad_token="[PAD]",
        )

    def predict(self, inputs: list[str]) -> list[dict]:
        if not inputs:
            return []
        encoded = self.tokenizer.encode_batch(inputs)
        input_ids = np.array([enc.ids for enc in encoded], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encoded], dtype=np.int64)
        (last_hidden_state,) = self.session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        emb = mean_pool_and_normalize(last_hidden_state, attention_mask)
        return [{"embedding": row.tolist()} for row in emb]


def load_model(backend: str, model_path: str = "") -> Model:
    if backend == "hash-embed":
        return HashEmbedModel()
    if backend == "mock-llm":
        return MockLLM()
    if backend == "onnx":
        return OnnxModel(model_path)
    if backend == "onnx-text":
        return OnnxTextModel(model_path)
    if ":" in backend:  # "package.module:ClassName"
        mod_name, _, cls_name = backend.partition(":")
        return getattr(importlib.import_module(mod_name), cls_name)()
    raise ValueError(f"Unknown MODEL_BACKEND: {backend!r}")
