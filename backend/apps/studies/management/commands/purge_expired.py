from django.core.management.base import BaseCommand

from apps.studies.services import purge_expired


class Command(BaseCommand):
    help = "Delete stored studies (rows and image files) past their retention date. Run daily."

    def handle(self, *args, **opts):
        self.stdout.write(f"Purged {purge_expired()} expired studies")
