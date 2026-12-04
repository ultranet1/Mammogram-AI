import io

import pytest
from django.contrib.auth.models import Group, User
from PIL import Image
from rest_framework.test import APIClient

from apps.registry.models import ModelVersion
from apps.studies import client as client_module
from apps.studies.client import ModelServiceError, ServiceReading, UnsupportedImage


def png_bytes(size=(120, 90), value=128) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, value).save(buf, format="PNG")
    return buf.getvalue()


class FakeModelClient:
    """Stands in for the model service. Tests set `score`, `fail` or `ready` on the class."""

    score = 0.5
    fail: Exception | None = None
    ready = True
    calls: list = []

    def is_ready(self, version=None):
        return self.ready

    def read(self, image, version):
        FakeModelClient.calls.append(version)
        if self.fail:
            raise self.fail
        return ServiceReading(
            benign_score=1 - self.score, malignant_score=self.score,
            meta={"bbox": [1, 2, 30, 40], "original_size": [120, 90], "source_format": "png", "bit_depth": 8,
                  "notes": [], "timings_ms": {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5}},
            pngs={k: png_bytes() for k in ("original", "processed", "benign_cam", "malignant_cam")},
        )


@pytest.fixture(autouse=True)
def fake_model(settings, tmp_path):
    settings.MODEL_CLIENT_CLASS = "tests.conftest.FakeModelClient"
    settings.MEDIA_ROOT = str(tmp_path / "media")
    settings.REST_FRAMEWORK = {**settings.REST_FRAMEWORK, "NUM_PROXIES": None}
    client_module.get_client.cache_clear()
    FakeModelClient.score, FakeModelClient.fail, FakeModelClient.ready, FakeModelClient.calls = 0.5, None, True, []
    from django.core.cache import cache
    yield FakeModelClient
    cache.clear()
    client_module.get_client.cache_clear()


@pytest.fixture
def active_model(db):
    mv = ModelVersion.objects.create(version=1, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.29)
    mv.activate()
    return mv


@pytest.fixture
def researcher(db):
    user = User.objects.create_user("rhea", password="a-long-password-1")
    user.groups.add(Group.objects.get(name="researcher"))
    return user


@pytest.fixture
def viewer(db):
    user = User.objects.create_user("victor", password="a-long-password-2")
    user.groups.add(Group.objects.get(name="viewer"))
    return user


@pytest.fixture
def api():
    return APIClient()


def upload(content: bytes | None = None, name: str = "Patient_Jane_Doe_LEFT_CC.png"):
    from django.core.files.uploadedfile import SimpleUploadedFile
    return SimpleUploadedFile(name, content or png_bytes(), content_type="image/png")


@pytest.fixture(autouse=True)
def _cache_table(db, django_db_setup):
    from django.core.management import call_command
    call_command("createcachetable", verbosity=0)


__all__ = ["FakeModelClient", "ModelServiceError", "UnsupportedImage", "upload", "png_bytes"]
