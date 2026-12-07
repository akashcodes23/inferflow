"""Model backends. A backend maps a *batch* of inputs to a batch of outputs.

Batching is what makes serving efficient, so the interface is batch-first:

    class MyModel:
        name = "my-model"
        def predict(self, inputs: list[str]) -> list[dict]: ...

Select a backend with MODEL_BACKEND:
  hash-embed   - deterministic numpy text embeddings (default, no downloads)
  mock-llm     - returns canned text so the reliability-scoring path can be exercised
  onnx         - ONNX Runtime model loaded from MODEL_PATH (float input of shape [batch, dim])
  pkg.mod:Cls  - any importable class with the interface above
"""
from __future__ import annotations

import hashlib
import importlib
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


def load_model(backend: str, model_path: str = "") -> Model:
    if backend == "hash-embed":
        return HashEmbedModel()
    if backend == "mock-llm":
        return MockLLM()
    if backend == "onnx":
        return OnnxModel(model_path)
    if ":" in backend:  # "package.module:ClassName"
        mod_name, _, cls_name = backend.partition(":")
        return getattr(importlib.import_module(mod_name), cls_name)()
    raise ValueError(f"Unknown MODEL_BACKEND: {backend!r}")
