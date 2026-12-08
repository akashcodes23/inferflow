"""Compare OnnxTextModel embeddings against the PyTorch SentenceTransformer model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import sentence_transformers
import tokenizers
import torch
from sentence_transformers import SentenceTransformer

from inferflow.worker.models import OnnxTextModel

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "A fast auburn fox leaps above a sleepy canine.",
    "How do I reset my password on the portal?",
    "Steps to recover a forgotten account password.",
    "Quarterly revenue grew by 14.2% year over year.",
    "Python 3.12 introduces faster comprehensions and better error messages.",
    "Kubernetes pods restart automatically when liveness probes fail.",
    "Consistent hashing minimizes key remapping when nodes join or leave.",
    "Redis sorted sets are useful for sliding-window rate limiters.",
    "Espresso extraction depends on grind size, temperature, and pressure.",
    "The cat sat on the mat by the fireplace.",
    "Quantum chromodynamics describes the strong nuclear interaction.",
    "Please send the signed contract before Friday at 5 PM.",
    "Machine learning inference servers batch requests to improve throughput.",
    "ONNX Runtime executes computation graphs across CPU and GPU providers.",
    "The Eiffel Tower is located in Paris, France.",
    "Tokyo is the capital city of Japan.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
    "She sells seashells by the seashore.",
    "An apple a day keeps the doctor away.",
    "SELECT user_id, COUNT(*) FROM events GROUP BY user_id;",
    "HTTP 429 Too Many Requests indicates the client hit a rate limit.",
    "Circuit breakers prevent cascading failures in distributed systems.",
    "Electric vehicles rely on lithium-ion battery packs for energy storage.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose.",
    "The concert was postponed due to heavy rain and lightning.",
    "Can you recommend a good Italian restaurant near downtown?",
    "I need to book a flight from San Francisco to New York next Monday.",
    "Unit tests verify individual functions in isolation.",
    "Integration tests check that components work together end to end.",
    "A",
    "",
    "   ",
    "...",
    "Hello!",
    "12345 67890",
    "Bonjour, comment allez-vous aujourd'hui ? Le temps est magnifique à Paris.",
    "東京の天気は晴れで、桜がとてもきれいです。",
    "¿Dónde está la biblioteca más cercana? Necesito estudiar para el examen.",
    "Neural networks learn representations through gradient descent.",
    "Attention mechanisms weigh the relevance of each token in a sequence.",
    "Mean pooling averages token embeddings across non-padding positions.",
    "L2 normalization projects vectors onto the unit hypersphere.",
    "Docker containers package application code with its runtime dependencies.",
    "Prometheus scrapes metrics endpoints at configured intervals.",
    " ".join(["Distributed inference systems must balance latency, throughput, and reliability under varying load."] * 14),
    " ".join(["Tokenization splits text into subword units before positional embeddings and transformer layers run."] * 14),
    "Why is the sky blue during a clear afternoon?",
    "What is the capital of Germany?",
    "Berlin is a major cultural and political center in Europe.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/minilm"))
    parser.add_argument("--model-id", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    # Keep 50 varied sentences
    SENTENCES_50 = SENTENCES[:50] if len(SENTENCES) >= 50 else SENTENCES
    assert len(SENTENCES_50) == 50, f"Expected 50 sentences, got {len(SENTENCES_50)}"

    onnx_model = OnnxTextModel(str(args.model_dir))
    pt_model = SentenceTransformer(args.model_id)
    default_max_seq = pt_model.max_seq_length

    onnx_emb = np.array([r["embedding"] for r in onnx_model.predict(SENTENCES_50)], dtype=np.float32)

    # Compare against PyTorch at matched max_seq_length=128 (OnnxTextModel's truncation limit)
    pt_model.max_seq_length = 128
    pt_emb_128 = pt_model.encode(SENTENCES_50, normalize_embeddings=True)
    cos_128 = (onnx_emb * pt_emb_128).sum(axis=1)
    min_sim = float(cos_128.min())
    mean_sim = float(cos_128.mean())

    # Also record comparison against PyTorch's default max_seq_length (256)
    pt_model.max_seq_length = default_max_seq
    pt_emb_def = pt_model.encode(SENTENCES_50, normalize_embeddings=True)
    cos_def = (onnx_emb * pt_emb_def).sum(axis=1)
    min_sim_def = float(cos_def.min())
    mean_sim_def = float(cos_def.mean())

    max_tokens = max(len(onnx_model.tokenizer.encode(s).ids) for s in SENTENCES_50)
    print(f"Compared {len(SENTENCES_50)} sentences (max_tokens={max_tokens}, onnx_max_length=128)")
    print(f"Matched max_seq_length=128: min={min_sim:.6f}, mean={mean_sim:.6f}")
    print(f"Default max_seq_length={default_max_seq}: min={min_sim_def:.6f}, mean={mean_sim_def:.6f}")

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    md = "\n".join(
        [
            "# ONNX vs PyTorch Parity Check",
            "",
            f"- **Date:** {today}",
            f"- **Model:** `{args.model_id}`",
            f"- **Sentences:** {len(SENTENCES_50)} (short, >128 tokens, punctuation, numbers, non-English, empty/whitespace)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Min cosine similarity (`max_seq_length=128`) | {min_sim:.6f} |",
            f"| Mean cosine similarity (`max_seq_length=128`) | {mean_sim:.6f} |",
            f"| Min cosine similarity (default `max_seq_length={default_max_seq}`) | {min_sim_def:.6f} |",
            f"| Mean cosine similarity (default `max_seq_length={default_max_seq}`) | {mean_sim_def:.6f} |",
            f"| `torch` | `{torch.__version__}` |",
            f"| `onnxruntime` | `{onnxruntime.__version__}` |",
            f"| `tokenizers` | `{tokenizers.__version__}` |",
            f"| `sentence-transformers` | `{sentence_transformers.__version__}` |",
            "",
        ]
    )
    (out_dir / "parity.md").write_text(md)

    if min_sim <= 0.99:
        print(f"FAIL: minimum cosine similarity {min_sim:.6f} <= 0.99", file=sys.stderr)
        sys.exit(1)
    print("PASS: minimum cosine similarity > 0.99")


if __name__ == "__main__":
    main()
