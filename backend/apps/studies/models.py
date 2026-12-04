import os
import uuid

from django.conf import settings
from django.db import models, transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from apps.registry.models import ModelVersion


def _upload_to(instance, filename):
    return f"studies/{instance.study_id}/{filename}"


class Study(models.Model):
    """A stored reading. Holds no patient data: no original file, no DICOM header, no file name."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="studies")
    label = models.CharField(max_length=120, blank=True, help_text="Name chosen by the user, e.g. 'case 12 CC'")
    source_format = models.CharField(max_length=16)
    bit_depth = models.PositiveSmallIntegerField()
    original_width = models.PositiveIntegerField()
    original_height = models.PositiveIntegerField()
    image_sha256 = models.CharField(max_length=64, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    retain_until = models.DateTimeField(db_index=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "studies"

    def __str__(self):
        return self.label or str(self.id)


class Prediction(models.Model):
    IMAGE_FIELDS = ("original_png", "processed_png", "benign_cam_png", "malignant_cam_png")

    study = models.OneToOneField(Study, on_delete=models.CASCADE, related_name="prediction")
    model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name="predictions")
    benign_score = models.FloatField()
    malignant_score = models.FloatField()
    threshold = models.FloatField()
    label = models.CharField(max_length=16, choices=[("benign", "Benign class"), ("malignant", "Malignant class")])
    bbox = models.JSONField()
    notes = models.JSONField(default=list)
    timings_ms = models.JSONField(default=dict)
    original_png = models.FileField(upload_to=_upload_to)       # 8-bit preview: pixels only, no header
    processed_png = models.FileField(upload_to=_upload_to)
    benign_cam_png = models.FileField(upload_to=_upload_to)
    malignant_cam_png = models.FileField(upload_to=_upload_to)



@receiver(post_delete, sender=Prediction)
def _delete_image_files(sender, instance, **kwargs):
    # runs for cascades and bulk deletes too; after commit so a rollback keeps the files
    names = [getattr(instance, f).name for f in Prediction.IMAGE_FIELDS if getattr(instance, f)]
    storage = instance.original_png.storage

    def remove():
        for name in names:
            storage.delete(name)
        try:
            os.rmdir(storage.path(f"studies/{instance.study_id}"))
        except (OSError, NotImplementedError):  # not empty, or remote storage without folders
            pass

    transaction.on_commit(remove)
