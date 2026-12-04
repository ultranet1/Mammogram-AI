import json
from pathlib import Path

from django.db import models, transaction
from django.db.models import Q
from django.utils import timezone


class ModelVersion(models.Model):
    """One exported network version in model_repository/, and the threshold that goes with it."""

    name = models.CharField(max_length=64, default="resnet_cam2")
    version = models.PositiveIntegerField()
    architecture = models.CharField(max_length=64)
    roi_lambda = models.FloatField()
    threshold = models.FloatField(help_text="Malignant-class decision threshold, chosen on validation data")
    image_size = models.PositiveIntegerField(default=512)
    checkpoint_sha256 = models.CharField(max_length=64, blank=True)
    torchscript_sha256 = models.CharField(max_length=64, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    model_card = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=False)
    registered_at = models.DateTimeField(auto_now_add=True)
    activated_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-version"]
        constraints = [
            models.UniqueConstraint(fields=["name", "version"], name="unique_model_version"),
            models.UniqueConstraint(fields=["is_active"], condition=Q(is_active=True), name="one_active_model"),
        ]

    def __str__(self):
        return f"{self.name}:{self.version}"

    @property
    def label(self) -> str:
        return str(self)

    @classmethod
    def active(cls) -> "ModelVersion | None":
        return cls.objects.filter(is_active=True).first()

    @transaction.atomic
    def activate(self) -> None:
        ModelVersion.objects.filter(is_active=True).exclude(pk=self.pk).update(is_active=False)
        self.is_active = True
        self.activated_at = timezone.now()
        self.save(update_fields=["is_active", "activated_at"])

    @classmethod
    def from_card(cls, card_path: Path) -> "ModelVersion":
        card = json.loads(Path(card_path).read_text())
        return cls(
            name=card.get("name", "resnet_cam2"), version=int(card["version"]), architecture=card["architecture"],
            roi_lambda=float(card["roi_lambda"]), threshold=float(card["threshold"]),
            image_size=int(card.get("image_size", 512)), checkpoint_sha256=card.get("checkpoint_sha256") or "",
            torchscript_sha256=card.get("torchscript_sha256") or "", metrics=card.get("metrics", {}), model_card=card,
        )
