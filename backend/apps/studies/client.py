"""ModelClient."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from django.conf import settings
from django.utils.module_loading import import_string

DISCLAIMER = ("Research demonstration only. Not for clinical diagnosis, screening, triage or treatment. "
              "Scores are uncalibrated softmax outputs, not probabilities of cancer.")
READER = "mammo_reader"
PNG_OUTPUTS = {"ORIGINAL_PNG": "original", "PROCESSED_PNG": "processed",
               "BENIGN_CAM_PNG": "benign_cam", "MALIGNANT_CAM_PNG": "malignant_cam"}


class ModelServiceError(Exception):
    """The model service is down, slow or failed."""


class UnsupportedImage(Exception):
    """The model service could not read the upload as a mammogram."""


@dataclass
class ServiceReading:
    benign_score: float
    malignant_score: float
    meta: dict
    pngs: dict[str, bytes]


class ModelClient:
    def __init__(self, url: str | None = None, timeout: float | None = None):
        import tritonclient.http as http   # imported here so tests can swap the client without it

        self._http = http
        timeout = timeout or settings.MODEL_SERVICE_TIMEOUT_S
        url = url or settings.MODEL_SERVICE_URL
        self._client = http.InferenceServerClient(url, connection_timeout=timeout, network_timeout=timeout)
        self._probe = http.InferenceServerClient(url, connection_timeout=2, network_timeout=2)  # health checks

    def is_ready(self, version: int | None = None) -> bool:
        try:
            if version is None:
                return bool(self._probe.is_server_ready())
            return bool(self._probe.is_model_ready("resnet_cam2", str(version)))
        except Exception:
            return False

    def read(self, image: bytes, version: int) -> ServiceReading:
        from tritonclient.utils import InferenceServerException

        http = self._http
        inputs = [http.InferInput("IMAGE", [1], "BYTES"), http.InferInput("MODEL_VERSION", [1], "BYTES")]
        inputs[0].set_data_from_numpy(np.array([image], dtype=np.object_))
        inputs[1].set_data_from_numpy(np.array([str(version).encode()], dtype=np.object_))
        names = ["SCORES", "META", *PNG_OUTPUTS]
        try:
            result = self._client.infer(READER, inputs,
                                        outputs=[http.InferRequestedOutput(n, binary_data=True) for n in names])
        except InferenceServerException as exc:
            message = exc.message() or str(exc)
            if "UNSUPPORTED_IMAGE:" in message:
                raise UnsupportedImage(message.split("UNSUPPORTED_IMAGE:", 1)[1].strip()) from exc
            raise ModelServiceError(message) from exc
        except Exception as exc:   # connection refused, timeout
            raise ModelServiceError(f"Model service unreachable: {exc}") from exc
        scores = result.as_numpy("SCORES")
        return ServiceReading(
            benign_score=float(scores[0]), malignant_score=float(scores[1]),
            meta=json.loads(result.as_numpy("META")[0]),
            pngs={key: bytes(result.as_numpy(name)[0]) for name, key in PNG_OUTPUTS.items()},
        )


@lru_cache(maxsize=1)
def get_client():
    return import_string(settings.MODEL_CLIENT_CLASS)()
