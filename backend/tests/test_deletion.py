from pathlib import Path

import pytest
from django.contrib.auth.models import User

from apps.studies.models import Study

from .conftest import upload

pytestmark = pytest.mark.django_db


def _png_files(settings):
    return [p for p in Path(settings.MEDIA_ROOT).rglob("*.png")]


def test_deleting_a_user_removes_their_study_files(api, active_model, researcher, settings, django_capture_on_commit_callbacks):
    api.force_authenticate(researcher)
    api.post("/api/studies/", {"file": upload()}, format="multipart")
    assert len(_png_files(settings)) == 4
    with django_capture_on_commit_callbacks(execute=True):
        researcher.delete()
    assert not Study.objects.exists()
    assert _png_files(settings) == [], "image files left behind after the owner was deleted"
    assert list((Path(settings.MEDIA_ROOT) / "studies").iterdir()) == []


def test_admin_bulk_delete_removes_study_files(api, client, active_model, researcher, settings,
                                               django_capture_on_commit_callbacks):
    api.force_authenticate(researcher)
    sid = api.post("/api/studies/", {"file": upload()}, format="multipart").json()["id"]
    admin = User.objects.create_superuser("root", password="an-admin-password")
    client.force_login(admin)
    with django_capture_on_commit_callbacks(execute=True):
        client.post("/admin/studies/study/", {"action": "delete_selected", "_selected_action": [sid], "post": "yes"})
    assert not Study.objects.exists()
    assert _png_files(settings) == [], "image files left behind after admin bulk delete"


def test_rolled_back_delete_keeps_files(api, active_model, researcher, settings, django_capture_on_commit_callbacks):
    from django.db import transaction
    api.force_authenticate(researcher)
    api.post("/api/studies/", {"file": upload()}, format="multipart")
    with django_capture_on_commit_callbacks(execute=False) as callbacks:
        with transaction.atomic():
            Study.objects.all().delete()
            transaction.set_rollback(True)
    assert Study.objects.count() == 1 and len(_png_files(settings)) == 4 and callbacks == []
