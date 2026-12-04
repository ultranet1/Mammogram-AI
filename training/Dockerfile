# syntax=docker/dockerfile:1.7
# Training/export image, built from the repo root. GPU: TORCH_VARIANT=cu124
FROM python:3.11-slim
ARG TORCH_VARIANT=cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/mpl OUTPUT_ROOT=/workspace/outputs MODEL_REPOSITORY=/models DATA_ROOT=/data/CBIS-DDSM
# Pinned so exported TorchScript files load in the serving images (export with a torch no newer than Triton's).
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/${TORCH_VARIANT}
COPY model/pyproject.toml /opt/mammo/model/pyproject.toml
COPY model/mammo_model /opt/mammo/model/mammo_model
RUN pip install -e "/opt/mammo/model[dicom,tracking]" jupyterlab==4.4.* papermill==2.6.* ipykernel
WORKDIR /workspace
RUN mkdir -p /workspace /models /tmp/home && chmod 1777 /workspace /models /tmp/home
ENV HOME=/tmp/home
USER 10001
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/workspace"]
