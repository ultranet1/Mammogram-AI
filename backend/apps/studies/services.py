"""One reading: validate, ask the model service, apply the threshold, optionally store, audit."""

from __future__ import annotations

import base64
import hashlib
import uuid
from datetime import timedelta

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone

from apps.audit.models import record
from apps.registry.models import ModelVersion

from .client import UnsupportedImage, get_client
from .models import Prediction, Study


class NoActiveModel(Exception):
    pass


class UploadTooLarge(Exception):
    pass


def _label(score: float, threshold: float) -> str:
    return "malignant" if score >= threshold else "benign"


def run_reading(upload, *, user, store: bool, label: str = "") -> dict:
    """Returns the API payload. Raises NoActiveModel, UploadTooLarge, UnsupportedImage or ModelServiceError."""
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    if upload.size > limit:
        record("reject", actor=user, reason="too_large", size=upload.size)
        raise UploadTooLarge(f"File is larger than {settings.MAX_UPLOAD_MB} MB")
    mv = ModelVersion.active()
    if mv is None:
        raise NoActiveModel("No active model version")

    data = upload.read()
    try:
        reading = get_client().read(data, mv.version)
    except UnsupportedImage as exc:
        record("reject", actor=user, model_version=mv.label, reason="unsupported", message=str(exc)[:200])
        raise

    meta = reading.meta
    verdict = _label(reading.malignant_score, mv.threshold)
    payload = {
        "id": None,
        "stored": store,
        "label": verdict,
        "malignant_score": reading.malignant_score,
        "benign_score": reading.benign_score,
        "threshold": mv.threshold,
        "margin": reading.malignant_score - mv.threshold,
        "bbox": meta["bbox"],
        "original_size": meta["original_size"],
        "source_format": meta["source_format"],
        "bit_depth": meta["bit_depth"],
        "notes": meta["notes"],
        "timings_ms": meta["timings_ms"],
        "model_version": {"name": mv.name, "version": mv.version, "roi_lambda": mv.roi_lambda},
        "study_label": label,
        "created_at": timezone.now().isoformat(),
    }

    if not store:
        record("read", actor=user, model_version=mv.label, label=verdict)
        payload["images"] = {k: "data:image/png;base64," + base64.b64encode(v).decode() for k, v in reading.pngs.items()}
        return payload

    study_id = uuid.uuid4()
    with transaction.atomic():
        study = Study.objects.create(
            id=study_id, owner=user, label=label[:120], source_format=meta["source_format"],
            bit_depth=meta["bit_depth"], original_width=meta["original_size"][0], original_height=meta["original_size"][1],
            image_sha256=hashlib.sha256(data).hexdigest(),
            retain_until=timezone.now() + timedelta(days=settings.STUDY_RETENTION_DAYS),
        )
        prediction = Prediction(
            study=study, model_version=mv, benign_score=reading.benign_score, malignant_score=reading.malignant_score,
            threshold=mv.threshold, label=verdict, bbox=meta["bbox"], notes=meta["notes"], timings_ms=meta["timings_ms"],
        )
        prediction.study_id = study.id
        for field, key in (("original_png", "original"), ("processed_png", "processed"),
                           ("benign_cam_png", "benign_cam"), ("malignant_cam_png", "malignant_cam")):
            getattr(prediction, field).save(f"{key}.png", ContentFile(reading.pngs[key]), save=False)
        prediction.save()
        record("store", actor=user, study_id=study.id, model_version=mv.label, label=verdict)
    return study_payload(study)


def study_payload(study: Study) -> dict:
    p = study.prediction
    mv = p.model_version
    base = f"/api/studies/{study.id}/images"
    return {
        "id": str(study.id),
        "stored": True,
        "label": p.label,
        "malignant_score": p.malignant_score,
        "benign_score": p.benign_score,
        "threshold": p.threshold,
        "margin": p.malignant_score - p.threshold,
        "bbox": p.bbox,
        "original_size": [study.original_width, study.original_height],
        "source_format": study.source_format,
        "bit_depth": study.bit_depth,
        "notes": p.notes,
        "timings_ms": p.timings_ms,
        "model_version": {"name": mv.name, "version": mv.version, "roi_lambda": mv.roi_lambda},
        "study_label": study.label,
        "created_at": study.created_at.isoformat(),
        "retain_until": study.retain_until.isoformat(),
        "images": {k: f"{base}/{k}/" for k in ("original", "processed", "benign_cam", "malignant_cam")},
    }


def purge_expired(now=None) -> int:
    now = now or timezone.now()
    count = 0
    for study in Study.objects.filter(retain_until__lt=now).select_related("prediction"):
        sid = study.id
        study.delete()
        record("purge", study_id=sid)
        count += 1
    return count
