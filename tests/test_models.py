from pathlib import Path

import numpy as np
import pytest

from inferflow.worker.models import (
    HashEmbedModel,
    MockLLM,
    load_model,
    mean_pool_and_normalize,
)


def test_embeddings_are_deterministic_and_unit_norm():
    m = HashEmbedModel()
    a, b = m.predict(["hello world"]), m.predict(["hello world"])
    assert a == b
    assert abs(np.linalg.norm(a[0]["embedding"]) - 1.0) < 1e-3


def test_similar_text_is_closer_than_unrelated_text():
    m = HashEmbedModel()
    e = np.array([r["embedding"] for r in m.predict(
        ["the cat sat on the mat", "the cat sat on a mat", "quantum chromodynamics lecture"])])
    assert e[0] @ e[1] > e[0] @ e[2]


def test_batch_equals_individual_predictions():
    m = HashEmbedModel()
    texts = ["alpha beta", "gamma", "delta epsilon zeta"]
    batched = m.predict(texts)
    single = [m.predict([t])[0] for t in texts]
    for x, y in zip(batched, single):
        assert np.allclose(x["embedding"], y["embedding"], atol=1e-4)


def test_mock_llm_returns_text():
    assert MockLLM().predict(["hi"])[0]["text"] == "Echo: hi"


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        load_model("nope")


def test_onnx_backend_runs_a_real_model(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    dim, out = 32, 4
    w = np.random.default_rng(0).standard_normal((dim, out)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", dim])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", out])],
        [onnx.numpy_helper.from_array(w, "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "m.onnx"
    onnx.save(model, path)

    m = load_model("onnx", str(path))
    res = m.predict(["a b c", "d e"])
    assert len(res) == 2 and len(res[0]["output"]) == out


def test_mean_pool_and_normalize_on_fixed_arrays():
    token_embeddings = np.array(
        [
            [[3.0, 0.0], [1.0, 4.0], [1000.0, -1000.0]],
            [[0.0, 5.0], [99.0, 99.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    attention_mask = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int64)

    out = mean_pool_and_normalize(token_embeddings, attention_mask)

    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    expected = np.array([[inv_sqrt2, inv_sqrt2], [0.0, 1.0]], dtype=np.float32)
    assert out.shape == (2, 2)
    assert np.allclose(out, expected, atol=1e-6)
    assert np.allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-6)


def test_onnx_text_requires_model_path():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    with pytest.raises(ValueError):
        load_model("onnx-text", "")


def test_onnx_text_integration_similarity():
    model_dir = Path("models/minilm")
    if not (model_dir / "model.onnx").is_file() or not (model_dir / "tokenizer.json").is_file():
        pytest.skip("models/minilm not present; run scripts/export_model.py first")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")

    m = load_model("onnx-text", str(model_dir))
    assert m.name == "onnx-text"
    res = m.predict([
        "How do I reset my password?",
        "Steps to recover a forgotten password.",
        "The Eiffel Tower is in Paris.",
    ])
    emb = np.array([r["embedding"] for r in res], dtype=np.float32)
    assert emb.shape == (3, 384)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    assert float(emb[0] @ emb[1]) > float(emb[0] @ emb[2])


def test_onnx_text_respects_ort_intra_op_threads(monkeypatch):
    model_dir = Path("models/minilm")
    if not (model_dir / "model.onnx").is_file() or not (model_dir / "tokenizer.json").is_file():
        pytest.skip("models/minilm not present; run scripts/export_model.py first")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")

    monkeypatch.setenv("ORT_INTRA_OP_THREADS", "2")
    m = load_model("onnx-text", str(model_dir))
    opts = m.session.get_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
