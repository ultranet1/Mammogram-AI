"""Model architectures, a name-to-class registry and checkpoint loading."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetCAM2(nn.Module):
    """ResNet-50 with a two-class 1x1 CAM head: channel 0 benign, channel 1 malignant."""

    def __init__(self, n_classes: int = 2, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.cam_conv = nn.Conv2d(2048, n_classes, 1)

    def forward(self, x, return_cam: bool = False):
        cam = self.cam_conv(self.features(x))
        logits = F.adaptive_avg_pool2d(cam, 1).flatten(1)
        return (logits, cam) if return_cam else logits


class ConvNeXtCAM2(nn.Module):
    """ConvNeXt-Tiny with the same two-class 1x1 CAM head (768 channels in)."""

    def __init__(self, n_classes: int = 2, pretrained: bool = True):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.convnext_tiny(weights=weights).features
        self.cam_conv = nn.Conv2d(768, n_classes, kernel_size=1)

    def forward(self, x, return_cam: bool = False):
        cam = self.cam_conv(self.features(x))
        logits = F.adaptive_avg_pool2d(cam, 1).flatten(1)
        return (logits, cam) if return_cam else logits


ARCHITECTURES: dict[str, type[nn.Module]] = {
    "resnet50_cam2": ResNetCAM2,
    "convnext_tiny_cam2": ConvNeXtCAM2,
}


def build_model(architecture: str, pretrained: bool = True) -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](pretrained=pretrained)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: str | Path, architecture: str = "resnet50_cam2") -> nn.Module:
    """Strict state-dict load into an un-pretrained model (no ImageNet download)."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    model = build_model(architecture, pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.eval()


class CamExportWrapper(nn.Module):
    """Fixed-signature forward for TorchScript."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        return self.model(x, return_cam=True)


# --- Plain classifiers from the baseline notebooks (02, 05) -------------------

def build_resnet50_baseline(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet50_binary(dropout: float | None = None, pretrained: bool = True) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    head = nn.Linear(model.fc.in_features, 1)
    model.fc = head if dropout is None else nn.Sequential(nn.Dropout(p=dropout), head)
    return model
