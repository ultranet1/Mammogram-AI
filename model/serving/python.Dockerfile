# syntax=docker/dockerfile:1.7
# Development stand-in for Triton: same mammo_reader contract, same exported files. Build context: repository root.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLCONFIGDIR=/tmp/mpl
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY model/pyproject.toml /opt/mammo/model/pyproject.toml
COPY model/mammo_model /opt/mammo/model/mammo_model
RUN pip install "/opt/mammo/model[dicom]"
COPY model/serving /opt/mammo/serving
RUN useradd --uid 10001 --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=40s --retries=10 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/v2/health/ready').status==200 else 1)"
CMD ["python", "/opt/mammo/serving/python_server/server.py", "--repository", "/models"]
