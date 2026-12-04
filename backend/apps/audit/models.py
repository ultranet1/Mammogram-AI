from django.conf import settings
from django.db import models


class AuditEvent(models.Model):
    """Append-only record of who did what to which study with which model version."""

    class Action(models.TextChoices):
        READ = "read", "Reading without storage"
        STORE = "store", "Reading stored as a study"
        DELETE = "delete", "Study deleted"
        PURGE = "purge", "Study purged after retention date"
        REGISTER = "register", "Model version registered"
        PROMOTE = "promote", "Model version promoted"
        LOGIN = "login", "Signed in"
        REJECT = "reject", "Upload rejected"

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    action = models.CharField(max_length=16, choices=Action.choices)
    study_id = models.UUIDField(null=True, blank=True)          # kept after the study is deleted
    model_version = models.CharField(max_length=64, blank=True)  # e.g. "resnet_cam2:3"
    details = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def save(self, *args, **kwargs):
        if self.pk is not None:
            raise RuntimeError("Audit events are append-only")
        super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):
        raise RuntimeError("Audit events are append-only")

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M} {self.action} {self.model_version}"


def record(action: str, *, actor=None, study_id=None, model_version: str = "", **details) -> AuditEvent:
    user = actor if getattr(actor, "is_authenticated", False) else None
    return AuditEvent.objects.create(action=action, actor=user, study_id=study_id, model_version=model_version, details=details)
