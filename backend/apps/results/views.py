from drf_spectacular.utils import extend_schema, extend_schema_field
from rest_framework import serializers
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from .models import ResultTable


@extend_schema_field({"type": "array", "items": {"type": "array", "items": {
    "oneOf": [{"type": "string"}, {"type": "number"}], "nullable": True}}})
class RowsField(serializers.JSONField):
    pass


class ResultTableSerializer(serializers.ModelSerializer):
    columns = serializers.ListField(child=serializers.CharField())
    rows = RowsField()

    class Meta:
        model = ResultTable
        fields = ["slug", "title", "source", "columns", "rows"]


@extend_schema(responses=ResultTableSerializer(many=True), summary="Result tables")
@api_view(["GET"])
@permission_classes([AllowAny])
def results(request):
    return Response(ResultTableSerializer(ResultTable.objects.all(), many=True).data)
