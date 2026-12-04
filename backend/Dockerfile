# syntax=docker/dockerfile:1.7
# Django backend. Build context: backend/. No PyTorch in this image.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STATIC_ROOT=/app/staticfiles MEDIA_ROOT=/data/media MODEL_REPOSITORY=/models RESULTS_DIR=/app/results
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir \
    --retries 10 \
    --timeout 180 \
    -r requirements.txt
COPY . .
RUN useradd --uid 10001 --no-create-home app && mkdir -p /data/media /app/staticfiles && chown -R app /data /app/staticfiles
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=10 \
  CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://localhost:8000/api/health/'); sys.exit(0 if r.status == 200 else 1)"
ENTRYPOINT ["./entrypoint.sh"]
