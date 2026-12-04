"""Django -> tritonclient -> dev model server -> exported TorchScript, end to end."""

import io
import socket
import sys
import threading
from pathlib import Path

import pytest
from django.core.management import call_command

pytest.importorskip("torch")
pytest.importorskip("tritonclient.http")

from mammo_model.export import publish  # noqa: E402
from mammo_model.inference import Predictor, prepare  # noqa: E402
from mammo_model.models import load_checkpoint  # noqa: E402
from mammo_model.testing import make_phantom  # noqa: E402
from PIL import Image  # noqa: E402

from apps.studies import client as client_module  # noqa: E402

from .conftest import upload  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = next((p for p in (REPO / "checkpoints" / "resnet50_cam2_lambda0.5.pth",
                               REPO / "streamlit_app" / "resnet50_cam2_lambda0.5.pth") if p.exists()), None)
pytestmark = [pytest.mark.django_db, pytest.mark.skipif(CHECKPOINT is None, reason="checkpoint not available")]


def _png(seed=0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(make_phantom(seed=seed)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    repo = tmp_path_factory.mktemp("model_repository")
    model = load_checkpoint(CHECKPOINT)
    publish(repo, model, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.29, image_size=512,
            crop_pad_frac=0.02, parity_inputs=[prepare(_png()).tensor], checkpoint=CHECKPOINT)
    sys.path.insert(0, str(REPO / "model" / "serving" / "python_server"))
    from server import serve
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = serve(repo, "127.0.0.1", port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"repo": repo, "url": f"127.0.0.1:{port}", "predictor": Predictor(model)}
    server.shutdown()


@pytest.fixture
def real_client(settings, served):
    settings.MODEL_CLIENT_CLASS = "apps.studies.client.ModelClient"
    settings.MODEL_SERVICE_URL = served["url"]
    client_module.get_client.cache_clear()
    call_command("register_model", "--all-new", "--activate-if-none", "--repository", str(served["repo"]))
    yield
    client_module.get_client.cache_clear()


def test_read_end_to_end_matches_pytorch(api, real_client, served):
    image = _png(seed=1)
    r = api.post("/api/read/", {"file": upload(image)}, format="multipart")
    assert r.status_code == 200, r.content
    body = r.json()
    eager = served["predictor"].read(image)
    assert body["malignant_score"] == pytest.approx(eager.malignant_score, abs=1e-4)
    assert body["label"] == ("malignant" if eager.malignant_score >= 0.29 else "benign")
    assert body["bbox"] == eager.meta["bbox"] and body["model_version"]["version"] == 1


def test_bad_upload_is_415_through_the_real_service(api, real_client):
    r = api.post("/api/read/", {"file": upload(b"not an image at all", name="x.png")}, format="multipart")
    assert r.status_code == 415 and "Could not read the image" in r.json()["detail"]


def test_health_ok_with_real_service(api, real_client):
    assert api.get("/api/health/").json()["status"] == "ok"
