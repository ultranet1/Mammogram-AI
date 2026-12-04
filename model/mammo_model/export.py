"""Export a trained model for serving: TorchScript, parity check, model card, versioned folder."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import mammo_model
from mammo_model.models import CamExportWrapper, sha256_file

SERVED_NAME = "resnet_cam2"
DISCLAIMER = ("Research model. Not for clinical diagnosis, screening, triage or treatment. "
              "Scores are uncalibrated softmax outputs, not probabilities of cancer.")

TRITON_CONFIG = """name: "{name}"
backend: "pytorch"
max_batch_size: 0
version_policy: {{ all {{ }} }}
input [
  {{ name: "INPUT__0" data_type: TYPE_FP32 dims: [ 1, 3, -1, -1 ] }}
]
output [
  {{ name: "OUTPUT__0" data_type: TYPE_FP32 dims: [ 1, 2 ] }},
  {{ name: "OUTPUT__1" data_type: TYPE_FP32 dims: [ 1, 2, -1, -1 ] }}
]
instance_group [ {{ kind: KIND_CPU count: 1 }} ]
"""


def export_torchscript(model: torch.nn.Module, path: str | Path, image_size: int = 512) -> torch.jit.ScriptModule:
    wrapper = CamExportWrapper(model.cpu().eval()).eval()
    example = torch.zeros(1, 3, image_size, image_size)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)
    # no torch.jit.freeze: BN folding shifted CAMs by 1.6e-4
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(path))
    return traced


@torch.no_grad()
def verify_export(model: torch.nn.Module, exported, inputs: list[np.ndarray], atol: float = 1e-4) -> float:
    """Largest absolute difference between eager and exported logits and CAMs; raises above atol."""
    model = model.cpu().eval()
    worst = 0.0
    for arr in inputs:
        x = torch.as_tensor(arr, dtype=torch.float32)
        if x.ndim == 3:
            x = x[None]
        ref_logits, ref_cam = model(x, return_cam=True)
        out_logits, out_cam = exported(x)
        worst = max(worst, float((ref_logits - out_logits).abs().max()), float((ref_cam - out_cam).abs().max()))
    if worst > atol:
        raise AssertionError(f"Exported model differs from PyTorch by {worst:.2e} (> {atol:.0e}); not publishing")
    return worst


def next_version(repository: str | Path, name: str = SERVED_NAME) -> int:
    root = Path(repository) / name
    versions = [int(p.name) for p in root.glob("*") if p.is_dir() and p.name.isdigit()]
    return max(versions, default=0) + 1


def publish(
    repository: str | Path,
    model: torch.nn.Module,
    *,
    architecture: str,
    roi_lambda: float,
    threshold: float,
    image_size: int,
    crop_pad_frac: float,
    parity_inputs: list[np.ndarray],
    checkpoint: str | Path | None = None,
    metrics: dict | None = None,
    split_hash: str | None = None,
    experiment: str | None = None,
    name: str = SERVED_NAME,
) -> tuple[int, Path]:
    """Write <repository>/<name>/<version>/{model.pt, model_card.json} and the Triton config."""
    repository = Path(repository)
    (repository / name).mkdir(parents=True, exist_ok=True)
    config = repository / name / "config.pbtxt"
    if not config.exists():
        config.write_text(TRITON_CONFIG.format(name=name))

    version = next_version(repository, name)
    folder = repository / name / str(version)
    folder.mkdir(parents=True)
    try:
        exported = export_torchscript(model, folder / "model.pt", image_size)
        max_diff = verify_export(model, exported, parity_inputs)
    except Exception:
        shutil.rmtree(folder)  # never leave a half-written version for the server to load
        raise
    card = {
        "name": name,
        "version": version,
        "architecture": architecture,
        "roi_lambda": roi_lambda,
        "threshold": float(threshold),
        "image_size": image_size,
        "crop_pad_frac": crop_pad_frac,
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
        "torchscript_sha256": sha256_file(folder / "model.pt"),
        "export_max_abs_diff": max_diff,
        "metrics": metrics or {},
        "split_hash": split_hash,
        "experiment": experiment,
        "mammo_model_version": mammo_model.__version__,
        "torch_version": torch.__version__,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
    }
    (folder / "model_card.json").write_text(json.dumps(card, indent=2))
    return version, folder
