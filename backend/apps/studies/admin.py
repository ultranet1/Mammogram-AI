from django.contrib import admin

from .models import Prediction, Study


class PredictionInline(admin.StackedInline):
    model = Prediction
    can_delete = False
    readonly_fields = [f.name for f in Prediction._meta.fields]


@admin.register(Study)
class StudyAdmin(admin.ModelAdmin):
    list_display = ("id", "label", "owner", "created_at", "retain_until")
    readonly_fields = [f.name for f in Study._meta.fields]
    inlines = [PredictionInline]

    def has_add_permission(self, request):
        return False
