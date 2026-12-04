"""One reading of one mammogram, split into the three serving steps."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from mammo_model.explain import cam_to_rgba, normalise_map, png_bytes, preview
from mammo_model.io import DecodedImage, UnsupportedImageError, decode_image
from mammo_model.preprocessing import preprocess_array, to_model_input

MIN_SIDE = 64


@dataclass
class Prepared:
    decoded: DecodedImage
    processed: np.ndarray                 # uint8 image_size x image_size
    bbox: tuple[int, int, int, int]
    tensor: np.ndarray                    # float32 [1, 3, H, W]
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Reading:
    benign_score: float
    malignant_score: float
    benign_cam: np.ndarray                # [0, 1], image_size x image_size
    malignant_cam: np.ndarray
    meta: dict
    pngs: dict[str, bytes]


def prepare(data: bytes, image_size: int = 512, pad_frac: float = 0.02) -> Prepared:
    t0 = time.perf_counter()
    decoded = decode_image(data)
    h, w = decoded.gray.shape
    if min(h, w) < MIN_SIDE:
        raise UnsupportedImageError(f"Image is {w}x{h} px; at least {MIN_SIDE} px per side is needed")
    processed, bbox = preprocess_array(decoded.gray, size=image_size, pad_frac=pad_frac)
    tensor = to_model_input(processed)[None].astype(np.float32)
    return Prepared(decoded, processed, bbox, tensor, {"preprocess": round((time.perf_counter() - t0) * 1000, 1)})


def finalize(logits: np.ndarray, cams: np.ndarray, prepared: Prepared, preview_side: int = 1024) -> Reading:
    t0 = time.perf_counter()
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=1)[0].numpy()
    size = prepared.processed.shape[0]
    up = F.interpolate(torch.as_tensor(cams, dtype=torch.float32), size=(size, size),
                       mode="bilinear", align_corners=False)[0].numpy()
    benign, malignant = normalise_map(up[0]), normalise_map(up[1])
    pngs = {
        "original": png_bytes(preview(prepared.decoded.gray, preview_side)),
        "processed": png_bytes(prepared.processed),
        "benign_cam": png_bytes(cam_to_rgba(benign)),
        "malignant_cam": png_bytes(cam_to_rgba(malignant)),
    }
    h, w = prepared.decoded.gray.shape
    timings = dict(prepared.timings_ms)
    timings["postprocess"] = round((time.perf_counter() - t0) * 1000, 1)
    meta = {
        "bbox": [int(v) for v in prepared.bbox],
        "original_size": [int(w), int(h)],
        "source_format": prepared.decoded.source_format,
        "bit_depth": int(prepared.decoded.bit_depth),
        "notes": list(prepared.decoded.notes),
        "timings_ms": timings,
    }
    return Reading(float(probs[0]), float(probs[1]), benign, malignant, meta, pngs)


class Predictor:
    """Eager PyTorch path: parity reference for the exported model, and the dev server's engine."""

    def __init__(self, model: torch.nn.Module, *, image_size: int = 512, pad_frac: float = 0.02, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.image_size = image_size
        self.pad_frac = pad_frac
        self.device = torch.device(device)

    @torch.inference_mode()
    def run(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, cams = self.model(torch.from_numpy(tensor).to(self.device), return_cam=True)
        return logits.float().cpu().numpy(), cams.float().cpu().numpy()

    def read(self, data: bytes) -> Reading:
        prepared = prepare(data, self.image_size, self.pad_frac)
        t0 = time.perf_counter()
        logits, cams = self.run(prepared.tensor)
        prepared.timings_ms["inference"] = round((time.perf_counter() - t0) * 1000, 1)
        return finalize(logits, cams, prepared)
