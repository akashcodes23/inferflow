"""Export sentence-transformers/all-MiniLM-L6-v2 to ONNX with tokenizer.json."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OUTPUT_DIR = Path("models/minilm")


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def export_model(model_id: str = DEFAULT_MODEL_ID, output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
    tokenizer_path = output_dir / "tokenizer.json"

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    base_model = AutoModel.from_pretrained(model_id)
    base_model.eval()
    wrapper = _OnnxWrapper(base_model)

    sample = tokenizer(
        ["hello world", "sentence embeddings with onnx runtime"],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    export_kwargs: dict = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["last_hidden_state"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        "opset_version": 14,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(onnx_path),
            **export_kwargs,
        )

    tokenizer.backend_tokenizer.save(str(tokenizer_path))
    print(f"Exported ONNX model to {onnx_path} and tokenizer to {tokenizer_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    export_model(args.model_id, args.output_dir)


if __name__ == "__main__":
    main()
