from drf_spectacular.utils import extend_schema, extend_schema_field
from rest_framework import serializers
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from apps.studies.client import DISCLAIMER

from .models import ModelVersion


@extend_schema_field({"type": "object", "additionalProperties": {"type": "number"}})
class MetricsField(serializers.JSONField):
    pass


class ActiveModelSerializer(serializers.ModelSerializer):
    metrics = MetricsField()
    disclaimer = serializers.SerializerMethodField()
    trained_on = serializers.SerializerMethodField()

    class Meta:
        model = ModelVersion
        fields = ["name", "version", "architecture", "roi_lambda", "threshold", "image_size", "checkpoint_sha256",
                  "torchscript_sha256", "metrics", "activated_at", "trained_on", "disclaimer"]

    def get_disclaimer(self, _obj) -> str:
        return DISCLAIMER

    def get_trained_on(self, _obj) -> str:
        return "CBIS-DDSM mass cases, patient-disjoint splits"


@extend_schema(responses=ActiveModelSerializer)
@api_view(["GET"])
@permission_classes([AllowAny])
def active_model(request):
    mv = ModelVersion.active()
    if mv is None:
        return Response({"detail": "No active model. Run `make export-model`, then promote a version in admin."}, status=503)
    return Response(ActiveModelSerializer(mv).data)
