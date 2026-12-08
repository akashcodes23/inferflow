# ONNX vs PyTorch Parity Check

- **Date:** 2026-12-08
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Sentences:** 50 (short, >128 tokens, punctuation, numbers, non-English, empty/whitespace)

| Metric | Value |
|---|---:|
| Min cosine similarity (`max_seq_length=128`) | 1.000000 |
| Mean cosine similarity (`max_seq_length=128`) | 1.000000 |
| Min cosine similarity (default `max_seq_length=256`) | 0.960052 |
| Mean cosine similarity (default `max_seq_length=256`) | 0.998712 |
| `torch` | `2.14.1` |
| `onnxruntime` | `1.20.1` |
| `tokenizers` | `0.23.3` |
| `sentence-transformers` | `6.3.0` |
