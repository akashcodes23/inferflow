import numpy as np
import pytest

from inferflow.worker.models import HashEmbedModel, MockLLM, load_model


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
