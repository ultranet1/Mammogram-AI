# syntax=docker/dockerfile:1.7
# Built from the repo root. If Triton can't run on your machine, use MODEL_SERVER=python.
ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:26.11-py3
FROM ${TRITON_IMAGE}

# the python backend uses Triton's own interpreter
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY model/pyproject.toml /opt/mammo/model/pyproject.toml
COPY model/mammo_model /opt/mammo/model/mammo_model
RUN pip install --no-cache-dir "/opt/mammo/model[dicom]"
COPY model/serving/triton /opt/mammo/triton

EXPOSE 8000 8001 8002
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=10 \
  CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/v2/health/ready').status==200 else 1)"

CMD ["tritonserver", "--model-repository=/opt/mammo/triton", "--model-repository=/models", \
     "--model-control-mode=poll", "--repository-poll-secs=30", "--strict-readiness=true"]
