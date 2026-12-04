from django.contrib.auth import authenticate, login, logout
from django.views.decorators.csrf import ensure_csrf_cookie
from drf_spectacular.utils import extend_schema
from rest_framework import serializers, status
from rest_framework.decorators import api_view, permission_classes, throttle_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle

from apps.audit.models import record


class LoginSerializer(serializers.Serializer):
    username = serializers.CharField(max_length=150)
    password = serializers.CharField(max_length=256, style={"input_type": "password"})


class MeSerializer(serializers.Serializer):
    authenticated = serializers.BooleanField()
    username = serializers.CharField(allow_null=True)
    is_researcher = serializers.BooleanField()
    is_staff = serializers.BooleanField()


def _me(user) -> dict:
    if not user.is_authenticated:
        return {"authenticated": False, "username": None, "is_researcher": False, "is_staff": False}
    return {"authenticated": True, "username": user.get_username(),
            "is_researcher": user.is_superuser or user.groups.filter(name="researcher").exists(),
            "is_staff": user.is_staff}


@extend_schema(responses=MeSerializer, summary="Current user; also sets the CSRF cookie")
@api_view(["GET"])
@permission_classes([AllowAny])
@ensure_csrf_cookie
def me(request):
    return Response(_me(request.user))


@extend_schema(request=LoginSerializer, responses={200: MeSerializer, 400: None}, summary="Sign in (session cookie)")
@api_view(["POST"])
@permission_classes([AllowAny])
@throttle_classes([ScopedRateThrottle])
def login_view(request):
    form = LoginSerializer(data=request.data)
    form.is_valid(raise_exception=True)
    user = authenticate(request, **form.validated_data)
    if user is None:
        return Response({"detail": "Wrong user name or password"}, status=status.HTTP_400_BAD_REQUEST)
    login(request, user)
    record("login", actor=user)
    return Response(_me(user))


login_view.cls.throttle_scope = "login"


@extend_schema(request=None, responses={204: None}, summary="Sign out")
@api_view(["POST"])
@permission_classes([AllowAny])
def logout_view(request):
    logout(request)
    return Response(status=status.HTTP_204_NO_CONTENT)
