from django.contrib import admin, messages

from apps.audit.models import record

from .models import ModelVersion


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("__str__", "architecture", "roi_lambda", "threshold", "is_active", "registered_at", "activated_at")
    list_filter = ("is_active", "architecture")
    readonly_fields = [f.name for f in ModelVersion._meta.fields if f.name != "threshold"]
    actions = ["promote"]

    @admin.action(description="Promote the selected version to active")
    def promote(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one version to promote.", messages.ERROR)
            return
        mv = queryset.first()
        mv.activate()
        record("promote", actor=request.user, model_version=mv.label)
        self.message_user(request, f"{mv} is now the active model.", messages.SUCCESS)

    def has_add_permission(self, request):
        return False   # versions come from model_repository via `register_model`
