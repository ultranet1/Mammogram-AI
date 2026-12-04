#!/bin/sh
# Prepare the database and model registry, then serve with gunicorn.
set -e
chmod +x backend/entrypoint.sh
python manage.py migrate --noinput
python manage.py createcachetable
python manage.py load_results
python manage.py collectstatic --noinput -v0
# Register exported versions found in the model repository; the first one becomes active.
python manage.py register_model --all-new --activate-if-none || echo "No model versions yet: run 'make export-model'"
if [ -n "$DJANGO_SUPERUSER_USERNAME" ] && [ -n "$DJANGO_SUPERUSER_PASSWORD" ]; then
  python manage.py shell -c "
from django.contrib.auth.models import Group, User
import os
name = os.environ['DJANGO_SUPERUSER_USERNAME']
if not User.objects.filter(username=name).exists():
    u = User.objects.create_superuser(name, os.environ.get('DJANGO_SUPERUSER_EMAIL', ''), os.environ['DJANGO_SUPERUSER_PASSWORD'])
    u.groups.add(Group.objects.get(name='researcher'))
    print('Created admin user', name)
"
fi
# Timeout above the 30 s model-service wait so a slow reading is not killed mid-request.
exec gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers "${GUNICORN_WORKERS:-3}" --timeout 60 --access-logfile -
