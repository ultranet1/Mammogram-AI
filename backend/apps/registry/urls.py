from django.urls import path

from . import views

urlpatterns = [path("models/active/", views.active_model, name="active-model")]
