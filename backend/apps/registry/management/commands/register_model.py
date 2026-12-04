from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.audit.models import record
from apps.registry.models import ModelVersion


class Command(BaseCommand):
    help = "Register exported model versions from the model repository (inactive unless asked)."

    def add_arguments(self, parser):
        parser.add_argument("--model-version", type=int, help="register this version only")
        parser.add_argument("--all-new", action="store_true", help="register every version not yet registered")
        parser.add_argument("--activate", action="store_true", help="make the registered version active")
        parser.add_argument("--activate-if-none", action="store_true", help="activate the newest version if none is active")
        parser.add_argument("--repository", default=None)
        parser.add_argument("--name", default="resnet_cam2")

    def handle(self, *args, **opts):
        root = Path(opts["repository"] or settings.MODEL_REPOSITORY) / opts["name"]
        if opts["model_version"] is None and not opts["all_new"]:
            raise CommandError("Pass --model-version N or --all-new")
        folders = [root / str(opts["model_version"])] if opts["model_version"] else sorted(
            (p for p in root.glob("[0-9]*") if p.is_dir()), key=lambda p: int(p.name))
        registered = []
        for folder in folders:
            card = folder / "model_card.json"
            if not card.is_file():
                if opts["model_version"]:
                    raise CommandError(f"No model card at {card}")
                continue
            mv = ModelVersion.from_card(card)
            if ModelVersion.objects.filter(name=mv.name, version=mv.version).exists():
                continue
            mv.save()
            record("register", model_version=mv.label, threshold=mv.threshold, roi_lambda=mv.roi_lambda)
            registered.append(mv)
            self.stdout.write(f"Registered {mv} (threshold {mv.threshold}, inactive)")

        target = None
        if opts["activate"] and opts["model_version"]:
            target = ModelVersion.objects.get(name=opts["name"], version=opts["model_version"])
        elif opts["activate"] and registered:
            target = registered[-1]
        elif opts["activate_if_none"] and ModelVersion.active() is None:
            target = ModelVersion.objects.filter(name=opts["name"]).order_by("-version").first()
        if target:
            target.activate()
            record("promote", model_version=target.label, via="register_model")
            self.stdout.write(f"Activated {target}")
        if not registered and not target:
            self.stdout.write("Nothing new to register")
