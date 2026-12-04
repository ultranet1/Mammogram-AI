"""Explainability: CAM normalisation, colour overlays, Grad-CAM and PNG encoding."""

from __future__ import annotations

import io

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mammo_model.preprocessing import to_model_input


def normalise_map(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32) - float(arr.min())
    peak = float(arr.max())
    return arr / peak if peak > 0 else arr


def overlay_cam(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45, cmap: str = "magma") -> np.ndarray:
    """RGB float image: grayscale blended with a colour-mapped CAM (figures, galleries)."""
    g = gray.astype(np.float32)
    if g.max() > 1:
        g = g / 255.0
    heat = matplotlib.colormaps[cmap](np.clip(cam, 0, 1))[..., :3]
    return np.clip((1 - alpha) * np.dstack([g, g, g]) + alpha * heat, 0, 1)


def cam_to_rgba(cam: np.ndarray, cmap: str = "inferno", floor: float = 0.35) -> np.ndarray:
    """Colour-mapped CAM as uint8 RGBA, transparent below `floor`, for stacking in a viewer."""
    cam = np.clip(cam.astype(np.float32), 0.0, 1.0)
    rgba = matplotlib.colormaps[cmap](cam)
    rgba[..., 3] = np.clip((cam - floor) / max(1.0 - floor, 1e-6), 0.0, 1.0) ** 0.6
    return np.round(rgba * 255).astype(np.uint8)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def preview(gray: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale >= 1:
        return gray
    return np.asarray(Image.fromarray(gray).resize((round(w * scale), round(h * scale)), Image.LANCZOS))


def resnet_gradcam(model, image: np.ndarray, *, device, target_class: int = 1, output_size: int = 224) -> np.ndarray:
    """Grad-CAM at layer4[-1] of a torchvision ResNet classifier (baseline notebooks 03-05)."""
    activations, gradients = [], []
    layer = model.layer4[-1]
    h1 = layer.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h2 = layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))
    try:
        model.zero_grad(set_to_none=True)
        x = torch.from_numpy(to_model_input(image)).unsqueeze(0).to(device)
        model(x)[:, target_class].sum().backward()
        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(output_size, output_size), mode="bilinear", align_corners=False)
        return normalise_map(cam.squeeze().detach().cpu().numpy())
    finally:
        h1.remove()
        h2.remove()
