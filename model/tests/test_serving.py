"""Phase 3 gate."""

import importlib.util
import io
import json
import socket
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mammo_model.export import publish
from mammo_model.inference import Predictor, prepare
from mammo_model.testing import make_phantom

SERVING = Path(__file__).resolve().parents[1] / "serving"
http = pytest.importorskip("tritonclient.http")
from tritonclient.utils import InferenceServerException  # noqa: E402


def _png(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(make_phantom(seed=seed, lesion=(0.25 + 0.02 * seed, 0.3 + 0.02 * seed, 0.06))).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def repository(model, checkpoint, tmp_path_factory):
    repo = tmp_path_factory.mktemp("model_repository")
    inputs = [prepare(_png(s)).tensor for s in range(2)]
    publish(repo, model, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.29, image_size=512,
            crop_pad_frac=0.02, parity_inputs=inputs, checkpoint=checkpoint)
    publish(repo, model, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.35, image_size=384,
            crop_pad_frac=0.02, parity_inputs=[prepare(_png(0), 384).tensor])
    return repo


@pytest.fixture(scope="module")
def client(repository):
    sys.path.insert(0, str(SERVING / "python_server"))
    from server import serve
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = serve(repository, "127.0.0.1", port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield http.InferenceServerClient(f"127.0.0.1:{port}")
    server.shutdown()


def _infer(client, image: bytes, version: str) -> dict:
    inputs = [http.InferInput("IMAGE", [1], "BYTES"), http.InferInput("MODEL_VERSION", [1], "BYTES")]
    inputs[0].set_data_from_numpy(np.array([image], dtype=np.object_))
    inputs[1].set_data_from_numpy(np.array([version.encode()], dtype=np.object_))
    names = ["SCORES", "META", "ORIGINAL_PNG", "PROCESSED_PNG", "BENIGN_CAM_PNG", "MALIGNANT_CAM_PNG"]
    result = client.infer("mammo_reader", inputs, outputs=[http.InferRequestedOutput(n, binary_data=True) for n in names])
    return {n: result.as_numpy(n) for n in names}


def _rgba(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png))).astype(int)


def test_server_ready_with_both_versions(client):
    assert client.is_server_ready()
    assert client.is_model_ready("resnet_cam2", "1") and client.is_model_ready("resnet_cam2", "2")


def test_twenty_images_match_pytorch(client, model):
    predictor = Predictor(model)
    for seed in range(20):
        image = _png(seed)
        served, eager = _infer(client, image, "1"), predictor.read(image)
        np.testing.assert_allclose(served["SCORES"], [eager.benign_score, eager.malignant_score], atol=1e-4)
        meta = json.loads(served["META"][0])
        assert meta["bbox"] == eager.meta["bbox"] and meta["original_size"] == eager.meta["original_size"]
        for name, key in (("BENIGN_CAM_PNG", "benign_cam"), ("MALIGNANT_CAM_PNG", "malignant_cam"), ("PROCESSED_PNG", "processed")):
            assert np.abs(_rgba(served[name][0]) - _rgba(eager.pngs[key])).max() <= 1, (seed, name)


def test_request_selects_version(client):
    v1, v2 = _infer(client, _png(3), "1"), _infer(client, _png(3), "2")
    assert _rgba(v1["PROCESSED_PNG"][0]).shape == (512, 512)
    assert _rgba(v2["PROCESSED_PNG"][0]).shape == (384, 384)       # v2 was exported at 384 px


def test_unknown_version_and_bad_image_errors(client):
    with pytest.raises(InferenceServerException, match="UNKNOWN_VERSION"):
        _infer(client, _png(0), "99")
    with pytest.raises(InferenceServerException, match="UNSUPPORTED_IMAGE"):
        _infer(client, b"not an image", "1")


# ------------------------------------------------- Triton BLS model against a stand-in pb_utils

def _fake_pb_utils(repository: Path):
    pb = types.ModuleType("triton_python_backend_utils")

    class Tensor:
        def __init__(self, name, array):
            self._name, self._array = name, np.asarray(array)

        def name(self):
            return self._name

        def as_numpy(self):
            return self._array

    class TritonError:
        def __init__(self, msg):
            self._msg = msg

        def message(self):
            return self._msg

    class InferenceResponse:
        def __init__(self, output_tensors, error=None):
            self.output_tensors, self._error = output_tensors, error

        def has_error(self):
            return self._error is not None

        def error(self):
            return self._error

    networks = {}

    class InferenceRequest:
        def __init__(self, model_name, requested_output_names, inputs, model_version=-1, **_):
            assert model_name == "resnet_cam2" and model_version > 0
            self.version, self.inputs = str(model_version), inputs

        def exec(self):
            if self.version not in networks:
                networks[self.version] = torch.jit.load(str(repository / "resnet_cam2" / self.version / "model.pt"))
            with torch.inference_mode():
                logits, cam = networks[self.version](torch.from_numpy(self.inputs[0].as_numpy()))
            return InferenceResponse([Tensor("OUTPUT__0", logits.numpy()), Tensor("OUTPUT__1", cam.numpy())])

    def by_name(obj, name):
        tensors = obj.inputs if hasattr(obj, "inputs") else obj.output_tensors
        return next(t for t in tensors if t.name() == name)

    pb.Tensor, pb.TritonError, pb.InferenceResponse, pb.InferenceRequest = Tensor, TritonError, InferenceResponse, InferenceRequest
    pb.get_input_tensor_by_name = pb.get_output_tensor_by_name = by_name
    return pb


def test_triton_bls_model_matches_dev_server(repository, client):
    sys.modules["triton_python_backend_utils"] = pb = _fake_pb_utils(repository)
    spec = importlib.util.spec_from_file_location("mammo_reader_model", SERVING / "triton" / "mammo_reader" / "1" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.TritonPythonModel()
    reader.initialize({"model_config": json.dumps({"parameters": {"MODEL_REPOSITORY": {"string_value": str(repository)}}})})

    class Req:
        def __init__(self, image, version):
            self.inputs = [pb.Tensor("IMAGE", np.array([image], dtype=np.object_)),
                           pb.Tensor("MODEL_VERSION", np.array([version.encode()], dtype=np.object_))]

    ok, unknown, bad = reader.execute([Req(_png(5), "1"), Req(_png(5), "7"), Req(b"junk", "1")])
    served = _infer(client, _png(5), "1")
    scores = pb.get_output_tensor_by_name(ok, "SCORES").as_numpy()
    np.testing.assert_allclose(scores, served["SCORES"], atol=1e-6)
    assert json.loads(pb.get_output_tensor_by_name(ok, "META").as_numpy()[0])["bbox"] == json.loads(served["META"][0])["bbox"]
    assert unknown.error().message().startswith("UNKNOWN_VERSION")
    assert bad.error().message().startswith("UNSUPPORTED_IMAGE")


def test_triton_config_matches_contract():
    sys.path.insert(0, str(SERVING))
    from contract import INPUTS, OUTPUTS
    config = (SERVING / "triton" / "mammo_reader" / "config.pbtxt").read_text()
    for name in (*INPUTS, *OUTPUTS):
        assert f'name: "{name}"' in config, name


def test_server_answers_errors_instead_of_dropping_the_connection(client, monkeypatch):
    import mammo_model.io as mio
    import server
    monkeypatch.setattr(mio, "MAX_PIXELS", 1000)
    with pytest.raises(InferenceServerException, match="UNSUPPORTED_IMAGE"):
        _infer(client, _png(0), "1")
    monkeypatch.setattr(mio, "MAX_PIXELS", 120_000_000)
    monkeypatch.setattr(server, "finalize", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(InferenceServerException, match="INTERNAL: RuntimeError: boom"):
        _infer(client, _png(0), "1")


def test_triton_model_isolates_a_failing_request(repository):
    sys.modules["triton_python_backend_utils"] = pb = _fake_pb_utils(repository)
    spec = importlib.util.spec_from_file_location("mammo_reader_model2", SERVING / "triton" / "mammo_reader" / "1" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.TritonPythonModel()
    reader.initialize({"model_config": json.dumps({"parameters": {"MODEL_REPOSITORY": {"string_value": str(repository)}}})})

    class Req:
        def __init__(self, image):
            self.inputs = [pb.Tensor("IMAGE", np.array([image], dtype=np.object_)),
                           pb.Tensor("MODEL_VERSION", np.array([b"1"], dtype=np.object_))]

    calls = {"n": 0}
    original = module.finalize

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    module.finalize = flaky
    bad, good = reader.execute([Req(_png(1)), Req(_png(2))])
    assert bad.error().message() == "INTERNAL: RuntimeError: boom"
    assert not good.has_error()
