# Mammogram AI (Breast Cancer Diagnosis)

Mammogram AI is an academic research prototype exploring mammogram image classification, radiologist-defined region-of-interest (ROI) guidance, localisation, multimodal fusion and anomaly detection. It is not a clinically validated diagnostic system. Localisation improved (pointing game 0.066 → 0.106), while classification stayed flat (ROC-AUC 0.777 → 0.781, not significant). The repo includes a web app that reads a mammogram and shows the model's attention map.

![Frontend UI](images/2-reading-attention-map.png)

![Frontend UI-2](images/3-reading-original-crop.png)


![Grad-CAM vs radiologist ROI](figures/Gradcam/resnet50_gradcam_roi_examples.png)

## Setup

Needs Docker, Make and Python 3.

```bash
chmod +x backend/entrypoint.sh
make bootstrap     # generate secrets, export checkpoint, build and start the stack
# Open http://localhost:8080
```

If the Triton image will not run on your machine, use `make up MODEL_SERVER=python` after `make env` and `make export-model`. The Python server is a development alternative, not a clinically validated inference service.

## Training

Put CBIS-DDSM under `./data/CBIS-DDSM`, run `make train`, then open `training/notebooks/mammo_end_to_end.ipynb` (settings in `training/configs/`). `make smoke` runs the notebook on synthetic data.

## Tools

| Part | Folder |
| --- | --- |
| React frontend | `frontend/` |
| Django API | `backend/` |
| Model code + serving (Triton) | `model/` |
| Notebook, configs, splits | `training/` |

`make test` runs all tests, `make e2e` runs the browser tests, `make help` lists everything else. The original project notebooks are in `archive/`, and the results in `results/`.

## Note

Research use only: not for diagnosis or screening. Datasets aren't included. MIT license.

## Validation and recent hardening

The development Python model server validates KServe binary tensor framing and request lengths before decoding. Malformed or truncated payloads now return HTTP 400 instead of risking an uncaught parsing error, and requests for unknown output tensors are rejected with HTTP 400. Regression coverage is in `model/tests/test_dev_server_protocol.py`.

Run `make install` to install local development dependencies, then `make test`. `make test-frontend` compares generated API types directly and does not require a Git checkout. The backend Docker health check uses the unauthenticated `/api/health/` endpoint (not the session-protected `/api/auth/me/`). Full-stack API, frontend, Docker, and browser checks additionally require their respective services and dependencies to be installed and running. This research prototype is not a clinically validated diagnostic device.
