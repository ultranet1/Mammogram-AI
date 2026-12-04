from django.db import connection
from django.http import FileResponse, Http404
from drf_spectacular.utils import OpenApiResponse, extend_schema
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes, permission_classes, throttle_classes
from rest_framework.parsers import MultiPartParser
from rest_framework.permissions import AllowAny, BasePermission, IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle

from apps.audit.models import record
from apps.registry.models import ModelVersion

from .client import ModelServiceError, UnsupportedImage, get_client
from .models import Study
from .serializers import HealthSerializer, ReadingSerializer, StudySummarySerializer, UploadSerializer
from .services import NoActiveModel, UploadTooLarge, run_reading, study_payload

ERRORS = {
    UnsupportedImage: (status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Could not read the image"),
    UploadTooLarge: (status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Upload too large"),
    NoActiveModel: (status.HTTP_503_SERVICE_UNAVAILABLE, "No active model version"),
    ModelServiceError: (status.HTTP_503_SERVICE_UNAVAILABLE, "Model service unavailable"),
}
IMAGE_KINDS = {"original": "original_png", "processed": "processed_png",
               "benign_cam": "benign_cam_png", "malignant_cam": "malignant_cam_png"}
_error_responses = {415: OpenApiResponse(description="Not a readable image"), 413: OpenApiResponse(description="Too large"),
                    429: OpenApiResponse(description="Rate limited"), 503: OpenApiResponse(description="Model unavailable")}


class IsResearcher(BasePermission):
    message = "Only researchers can store studies. Use /api/read/ for a reading that is not stored."

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and (user.is_superuser or user.groups.filter(name="researcher").exists()))


def _reading_response(request, *, store: bool):
    form = UploadSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    try:
        payload = run_reading(form.validated_data["file"], user=request.user, store=store,
                              label=form.validated_data.get("label", ""))
    except tuple(ERRORS) as exc:
        code, title = ERRORS[type(exc)]
        return Response({"detail": f"{title}: {exc}" if str(exc) else title}, status=code)
    return Response(payload, status=status.HTTP_201_CREATED if store else status.HTTP_200_OK)


@extend_schema(request={"multipart/form-data": UploadSerializer}, responses={200: ReadingSerializer, **_error_responses},
               summary="Read a mammogram without storing anything")
@api_view(["POST"])
@permission_classes([AllowAny])
@throttle_classes([ScopedRateThrottle])
@parser_classes([MultiPartParser])
def read(request):
    return _reading_response(request, store=False)


read.cls.throttle_scope = "read"


@extend_schema(methods=["GET"], responses=StudySummarySerializer(many=True), summary="Your stored studies")
@extend_schema(methods=["POST"], request={"multipart/form-data": UploadSerializer},
               responses={201: ReadingSerializer, **_error_responses}, summary="Read a mammogram and store it")
@api_view(["GET", "POST"])
@permission_classes([IsAuthenticated])
@throttle_classes([ScopedRateThrottle])
@parser_classes([MultiPartParser])
def studies(request):
    if request.method == "POST":
        if not IsResearcher().has_permission(request, None):
            return Response({"detail": IsResearcher.message}, status=status.HTTP_403_FORBIDDEN)
        return _reading_response(request, store=True)
    rows = []
    for s in Study.objects.filter(owner=request.user).select_related("prediction__model_version")[:200]:
        p = s.prediction
        rows.append({"id": str(s.id), "study_label": s.label, "label": p.label, "malignant_score": p.malignant_score,
                     "threshold": p.threshold, "created_at": s.created_at.isoformat(), "retain_until": s.retain_until.isoformat(),
                     "model_version": {"name": p.model_version.name, "version": p.model_version.version,
                                       "roi_lambda": p.model_version.roi_lambda},
                     "thumbnail": f"/api/studies/{s.id}/images/processed/"})
    return Response(rows)


studies.cls.throttle_scope = "store"


def _own_study(request, study_id) -> Study:
    try:
        return Study.objects.select_related("prediction__model_version").get(id=study_id, owner=request.user)
    except Study.DoesNotExist as exc:
        raise Http404 from exc


@extend_schema(methods=["GET"], responses=ReadingSerializer, summary="One stored study")
@extend_schema(methods=["DELETE"], responses={204: None}, summary="Delete a stored study and its images")
@api_view(["GET", "DELETE"])
@permission_classes([IsAuthenticated])
def study_detail(request, study_id):
    study = _own_study(request, study_id)
    if request.method == "DELETE":
        sid, mv = study.id, study.prediction.model_version.label
        study.delete()
        record("delete", actor=request.user, study_id=sid, model_version=mv)
        return Response(status=status.HTTP_204_NO_CONTENT)
    return Response(study_payload(study))


@extend_schema(responses={(200, "image/png"): OpenApiResponse(description="PNG image")}, summary="A stored study image")
@api_view(["GET"])
@permission_classes([IsAuthenticated])
def study_image(request, study_id, kind):
    if kind not in IMAGE_KINDS:
        raise Http404
    field = getattr(_own_study(request, study_id).prediction, IMAGE_KINDS[kind])
    response = FileResponse(field.open("rb"), content_type="image/png")
    response["Cache-Control"] = "private, max-age=3600"
    return response


@extend_schema(responses={200: HealthSerializer, 503: HealthSerializer}, summary="Database and model service status")
@api_view(["GET"])
@permission_classes([AllowAny])
def health(request):
    detail = None
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        database = True
    except Exception as exc:  # pragma: no cover - only when the database is down
        database, detail = False, f"database: {exc}"
    mv = ModelVersion.active() if database else None
    model_ok = get_client().is_ready(mv.version if mv else None)
    if mv is None and database:
        detail = "No active model version. Run `make export-model`."
    elif not model_ok:
        detail = "Model service not ready"
    ok = database and model_ok and mv is not None
    body = {"status": "ok" if ok else "degraded", "database": database, "model_service": model_ok,
            "active_model": mv.label if mv else None, "detail": detail}
    return Response(body, status=200 if ok else 503)
