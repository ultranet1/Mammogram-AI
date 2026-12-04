"""Triton Python-backend model `mammo_reader` (BLS)."""

import json
import time
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from mammo_model.inference import finalize, prepare
from mammo_model.io import UnsupportedImageError

NETWORK = "resnet_cam2"
PNG_OUTPUTS = {"ORIGINAL_PNG": "original", "PROCESSED_PNG": "processed",
               "BENIGN_CAM_PNG": "benign_cam", "MALIGNANT_CAM_PNG": "malignant_cam"}


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        self.repository = Path(config["parameters"]["MODEL_REPOSITORY"]["string_value"])
        self.cards = {}

    def _card(self, version: str) -> dict:
        if version not in self.cards:
            path = self.repository / NETWORK / version / "model_card.json"
            if not version.isdigit() or not path.is_file():
                raise KeyError(version)
            self.cards[version] = json.loads(path.read_text())
        return self.cards[version]

    def _error(self, message: str):
        return pb_utils.InferenceResponse(output_tensors=[], error=pb_utils.TritonError(message))

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                responses.append(self._read(request))
            except Exception as exc:  # one bad request must not fail the whole batch
                responses.append(self._error(f"INTERNAL: {type(exc).__name__}: {exc}"))
        return responses

    def _read(self, request):
        data = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy().reshape(-1)[0]
        version = pb_utils.get_input_tensor_by_name(request, "MODEL_VERSION").as_numpy().reshape(-1)[0]
        version = version.decode() if isinstance(version, bytes) else str(version)
        try:
            card = self._card(version)
        except KeyError:
            return self._error(f"UNKNOWN_VERSION: {version}")
        try:
            prepared = prepare(bytes(data), card["image_size"], card["crop_pad_frac"])
        except UnsupportedImageError as exc:
            return self._error(f"UNSUPPORTED_IMAGE: {exc}")

        t0 = time.perf_counter()
        network = pb_utils.InferenceRequest(
            model_name=NETWORK,
            model_version=int(version),
            requested_output_names=["OUTPUT__0", "OUTPUT__1"],
            inputs=[pb_utils.Tensor("INPUT__0", prepared.tensor)],
        ).exec()
        if network.has_error():
            return self._error(network.error().message())
        logits = pb_utils.get_output_tensor_by_name(network, "OUTPUT__0").as_numpy()
        cams = pb_utils.get_output_tensor_by_name(network, "OUTPUT__1").as_numpy()
        prepared.timings_ms["inference"] = round((time.perf_counter() - t0) * 1000, 1)

        reading = finalize(logits, cams, prepared)
        outputs = [
            pb_utils.Tensor("SCORES", np.array([reading.benign_score, reading.malignant_score], np.float32)),
            pb_utils.Tensor("META", np.array([json.dumps(reading.meta).encode()], dtype=np.object_)),
        ] + [pb_utils.Tensor(name, np.array([reading.pngs[key]], dtype=np.object_)) for name, key in PNG_OUTPUTS.items()]
        return pb_utils.InferenceResponse(output_tensors=outputs)
