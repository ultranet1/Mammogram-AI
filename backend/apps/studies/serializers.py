from rest_framework import serializers


class UploadSerializer(serializers.Serializer):
    file = serializers.FileField(help_text="PNG, JPEG, TIFF (8 or 16-bit) or DICOM")
    label = serializers.CharField(required=False, allow_blank=True, max_length=120,
                                  help_text="Optional name for a stored study; never taken from the file")


class ModelVersionRefSerializer(serializers.Serializer):
    name = serializers.CharField()
    version = serializers.IntegerField()
    roi_lambda = serializers.FloatField()


class ImagesSerializer(serializers.Serializer):
    original = serializers.CharField(help_text="Data URL (unstored reading) or API URL (stored study)")
    processed = serializers.CharField()
    benign_cam = serializers.CharField(help_text="RGBA PNG, transparent where activation is low")
    malignant_cam = serializers.CharField()


class ReadingSerializer(serializers.Serializer):
    id = serializers.CharField(allow_null=True, help_text="Study ID when stored, otherwise null")
    stored = serializers.BooleanField()
    label = serializers.ChoiceField(choices=["benign", "malignant"])
    malignant_score = serializers.FloatField()
    benign_score = serializers.FloatField()
    threshold = serializers.FloatField()
    margin = serializers.FloatField()
    bbox = serializers.ListField(child=serializers.IntegerField(), min_length=4, max_length=4)
    original_size = serializers.ListField(child=serializers.IntegerField(), min_length=2, max_length=2)
    source_format = serializers.CharField()
    bit_depth = serializers.IntegerField()
    notes = serializers.ListField(child=serializers.CharField())
    timings_ms = serializers.DictField(child=serializers.FloatField())
    model_version = ModelVersionRefSerializer()
    study_label = serializers.CharField(allow_blank=True)
    created_at = serializers.CharField()
    retain_until = serializers.CharField(required=False)
    images = ImagesSerializer()


class StudySummarySerializer(serializers.Serializer):
    id = serializers.CharField()
    study_label = serializers.CharField(allow_blank=True)
    label = serializers.ChoiceField(choices=["benign", "malignant"])
    malignant_score = serializers.FloatField()
    threshold = serializers.FloatField()
    model_version = ModelVersionRefSerializer()
    created_at = serializers.CharField()
    retain_until = serializers.CharField()
    thumbnail = serializers.CharField()


class HealthSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=["ok", "degraded"])
    database = serializers.BooleanField()
    model_service = serializers.BooleanField()
    active_model = serializers.CharField(allow_null=True)
    detail = serializers.CharField(allow_null=True)
