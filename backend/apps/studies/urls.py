from django.urls import path

from . import views

urlpatterns = [
    path("read/", views.read, name="read"),
    path("studies/", views.studies, name="studies"),
    path("studies/<uuid:study_id>/", views.study_detail, name="study-detail"),
    path("studies/<uuid:study_id>/images/<str:kind>/", views.study_image, name="study-image"),
    path("health/", views.health, name="health"),
]
