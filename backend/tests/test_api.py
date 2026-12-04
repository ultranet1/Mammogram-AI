import json
from datetime import timedelta
from pathlib import Path

import pytest
from django.core.management import call_command
from django.utils import timezone

from apps.audit.models import AuditEvent
from apps.registry.models import ModelVersion
from apps.results.models import ResultTable
from apps.studies.models import Study
from apps.studies.services import purge_expired

from .conftest import ModelServiceError, UnsupportedImage, upload

pytestmark = pytest.mark.django_db


# ---------------------------------------------------------------- reading without storage

def test_anonymous_read_applies_the_active_threshold(api, active_model, fake_model):
    fake_model.score = 0.30
    r = api.post("/api/read/", {"file": upload()}, format="multipart")
    assert r.status_code == 200, r.content
    body = r.json()
    assert body["label"] == "malignant" and body["threshold"] == 0.29 and body["stored"] is False
    assert body["images"]["processed"].startswith("data:image/png;base64,")
    assert body["model_version"] == {"name": "resnet_cam2", "version": 1, "roi_lambda": 0.5}
    assert fake_model.calls == [1]
    assert not Study.objects.exists()
    assert AuditEvent.objects.filter(action="read", model_version="resnet_cam2:1").count() == 1


def test_score_exactly_at_threshold_is_malignant_and_below_is_benign(api, active_model, fake_model):
    fake_model.score = 0.29
    assert api.post("/api/read/", {"file": upload()}, format="multipart").json()["label"] == "malignant"
    fake_model.score = 0.2899
    assert api.post("/api/read/", {"file": upload()}, format="multipart").json()["label"] == "benign"


def test_threshold_follows_the_promoted_version(api, active_model, fake_model):
    v2 = ModelVersion.objects.create(version=2, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.6)
    v2.activate()
    fake_model.score = 0.5
    body = api.post("/api/read/", {"file": upload()}, format="multipart").json()
    assert body["label"] == "benign" and body["threshold"] == 0.6 and fake_model.calls[-1] == 2


@pytest.mark.parametrize("error,code", [(UnsupportedImage("bad header"), 415), (ModelServiceError("down"), 503)])
def test_model_errors_map_to_http(api, active_model, fake_model, error, code):
    fake_model.fail = error
    r = api.post("/api/read/", {"file": upload()}, format="multipart")
    assert r.status_code == code and "detail" in r.json()


def test_no_active_model_is_503(api, db):
    assert api.post("/api/read/", {"file": upload()}, format="multipart").status_code == 503


def test_upload_too_large_is_413(api, active_model, settings):
    settings.MAX_UPLOAD_MB = 0
    assert api.post("/api/read/", {"file": upload()}, format="multipart").status_code == 413


def test_anonymous_reads_are_throttled(api, active_model, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle
    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {**ScopedRateThrottle.THROTTLE_RATES, "read": "3/min"})
    codes = [api.post("/api/read/", {"file": upload()}, format="multipart").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


# ---------------------------------------------------------------- stored studies

def test_storing_requires_researcher(api, active_model, viewer):
    assert api.post("/api/studies/", {"file": upload()}, format="multipart").status_code == 403
    api.force_authenticate(viewer)
    assert api.post("/api/studies/", {"file": upload()}, format="multipart").status_code == 403


def test_researcher_stores_without_patient_data(api, active_model, researcher, settings):
    api.force_authenticate(researcher)
    r = api.post("/api/studies/", {"file": upload(), "label": "case 12 CC"}, format="multipart")
    assert r.status_code == 201, r.content
    body = r.json()
    study = Study.objects.get(id=body["id"])
    assert study.label == "case 12 CC" and len(study.image_sha256) == 64
    stored = [f.name for f in Path(settings.MEDIA_ROOT).rglob("*") if f.is_file()]
    assert sorted(stored) == ["benign_cam.png", "malignant_cam.png", "original.png", "processed.png"]
    assert "Jane" not in json.dumps(body) and "Jane" not in json.dumps(list(AuditEvent.objects.values("details")))
    assert body["images"]["processed"] == f"/api/studies/{study.id}/images/processed/"
    assert study.retain_until > timezone.now() + timedelta(days=29)


def test_studies_are_private_to_their_owner(api, active_model, researcher, viewer):
    api.force_authenticate(researcher)
    sid = api.post("/api/studies/", {"file": upload()}, format="multipart").json()["id"]
    assert api.get(f"/api/studies/{sid}/images/malignant_cam/").status_code == 200
    assert len(api.get("/api/studies/").json()) == 1
    api.force_authenticate(viewer)
    assert api.get(f"/api/studies/{sid}/").status_code == 404
    assert api.get(f"/api/studies/{sid}/images/processed/").status_code == 404
    assert api.get("/api/studies/").json() == []


def test_delete_removes_files_and_is_audited(api, active_model, researcher, settings, django_capture_on_commit_callbacks):
    api.force_authenticate(researcher)
    sid = api.post("/api/studies/", {"file": upload()}, format="multipart").json()["id"]
    with django_capture_on_commit_callbacks(execute=True):
        assert api.delete(f"/api/studies/{sid}/").status_code == 204
    assert not Study.objects.exists()
    assert not [f for f in Path(settings.MEDIA_ROOT).rglob("*.png")]
    assert AuditEvent.objects.filter(action="delete", study_id=sid).exists()


def test_purge_expired(api, active_model, researcher, settings, django_capture_on_commit_callbacks):
    api.force_authenticate(researcher)
    sid = api.post("/api/studies/", {"file": upload()}, format="multipart").json()["id"]
    Study.objects.filter(id=sid).update(retain_until=timezone.now() - timedelta(seconds=1))
    with django_capture_on_commit_callbacks(execute=True):
        assert purge_expired() == 1
    assert AuditEvent.objects.filter(action="purge").count() == 1
    assert not list(Path(settings.MEDIA_ROOT).rglob("*.png"))


def test_audit_is_append_only(active_model):
    event = AuditEvent.objects.create(action="read")
    event.details = {"x": 1}
    with pytest.raises(RuntimeError):
        event.save()
    with pytest.raises(RuntimeError):
        event.delete()


# ---------------------------------------------------------------- auth with CSRF

def test_login_then_store_with_csrf(researcher, active_model):
    from rest_framework.test import APIClient
    api = APIClient(enforce_csrf_checks=True)
    assert api.get("/api/auth/me/").json()["authenticated"] is False
    token = api.cookies["csrftoken"].value
    assert api.post("/api/auth/login/", {"username": "rhea", "password": "wrong"}, HTTP_X_CSRFTOKEN=token).status_code == 400
    r = api.post("/api/auth/login/", {"username": "rhea", "password": "a-long-password-1"}, HTTP_X_CSRFTOKEN=token)
    assert r.status_code == 200 and r.json()["is_researcher"] is True
    token = api.cookies["csrftoken"].value
    assert api.post("/api/studies/", {"file": upload()}, format="multipart").status_code == 403   # no CSRF header
    assert api.post("/api/studies/", {"file": upload()}, format="multipart", HTTP_X_CSRFTOKEN=token).status_code == 201


# ---------------------------------------------------------------- registry, results, health

def _card(root: Path, version: int, threshold: float):
    folder = root / "resnet_cam2" / str(version)
    folder.mkdir(parents=True)
    (folder / "model_card.json").write_text(json.dumps({
        "name": "resnet_cam2", "version": version, "architecture": "resnet50_cam2", "roi_lambda": 0.5,
        "threshold": threshold, "image_size": 512, "metrics": {"roc_auc": 0.78}}))


def test_register_model_command(tmp_path, db):
    _card(tmp_path, 1, 0.29)
    call_command("register_model", "--all-new", "--activate-if-none", "--repository", str(tmp_path))
    assert ModelVersion.active().version == 1
    _card(tmp_path, 2, 0.31)
    call_command("register_model", "--all-new", "--activate-if-none", "--repository", str(tmp_path))
    assert ModelVersion.active().version == 1                            # new versions arrive inactive
    assert ModelVersion.objects.get(version=2).threshold == 0.31
    call_command("register_model", "--model-version", "2", "--activate", "--repository", str(tmp_path))
    assert ModelVersion.active().version == 2
    assert AuditEvent.objects.filter(action="register").count() == 2


def test_only_one_active_model(active_model):
    from django.db import IntegrityError, transaction
    with pytest.raises(IntegrityError), transaction.atomic():
        ModelVersion.objects.create(version=9, architecture="x", roi_lambda=0, threshold=0.5, is_active=True)


def test_admin_promote_action(client, active_model, db):
    from django.contrib.auth.models import User
    admin_user = User.objects.create_superuser("admin", password="an-admin-password")
    v2 = ModelVersion.objects.create(version=2, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.4)
    client.force_login(admin_user)
    r = client.post("/admin/registry/modelversion/", {"action": "promote", "_selected_action": [v2.pk]})
    assert r.status_code == 302 and ModelVersion.active() == v2
    assert AuditEvent.objects.filter(action="promote", model_version="resnet_cam2:2", actor=admin_user).exists()


def test_active_model_and_results_endpoints(api, active_model):
    body = api.get("/api/models/active/").json()
    assert body["version"] == 1 and body["threshold"] == 0.29 and "Research" in body["disclaimer"]
    call_command("load_results")
    tables = api.get("/api/results/").json()
    assert [t["slug"] for t in tables] == ["classification", "localisation", "backbones", "multimodal"]
    assert tables[0]["rows"][1][1] == pytest.approx(0.7808, abs=1e-4)
    assert ResultTable.objects.count() == 4


def test_health(api, active_model, fake_model):
    assert api.get("/api/health/").json() == {"status": "ok", "database": True, "model_service": True,
                                              "active_model": "resnet_cam2:1", "detail": None}
    fake_model.ready = False
    r = api.get("/api/health/")
    assert r.status_code == 503 and r.json()["detail"] == "Model service not ready"


def test_openapi_schema_validates(tmp_path):
    out = tmp_path / "openapi.yaml"
    call_command("spectacular", "--validate", "--fail-on-warn", "--file", str(out))
    text = out.read_text()
    for path in ("/api/read/", "/api/studies/", "/api/studies/{study_id}/", "/api/models/active/", "/api/results/", "/api/health/"):
        assert path in text, path


def test_storing_is_throttled(api, active_model, researcher, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle
    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {**ScopedRateThrottle.THROTTLE_RATES, "store": "2/min"})
    api.force_authenticate(researcher)
    codes = [api.post("/api/studies/", {"file": upload()}, format="multipart").status_code for _ in range(3)]
    assert codes == [201, 201, 429]
