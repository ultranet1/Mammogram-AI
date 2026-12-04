"""Breast crop, square padding, resize and ROI-mask registration."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_gray(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(gray.size, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    score = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    score[(omega <= 0) | (omega >= 1)] = 0
    return int(np.argmax(score))


def breast_bbox(gray: np.ndarray, pad_frac: float = 0.02) -> tuple[int, int, int, int]:
    """Largest bright connected region (Otsu), padded: (left, top, right, bottom)."""
    h, w = gray.shape
    mask = gray > max(otsu_threshold(gray), 5)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((7, 7)))
    labels, n = ndimage.label(mask)
    if n == 0:
        return (0, 0, w, h)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    ys, xs = np.where(labels == counts.argmax())
    if len(xs) == 0:
        return (0, 0, w, h)
    pad = int(round(pad_frac * max(h, w)))
    return (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + 1 + pad, w),
        min(int(ys.max()) + 1 + pad, h),
    )


def crop_pad_resize(arr: np.ndarray, bbox, size: int, resample) -> np.ndarray:
    left, top, right, bottom = bbox
    crop = Image.fromarray(arr).crop((left, top, right, bottom))
    crop_w, crop_h = crop.size
    side = max(crop_w, crop_h)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(crop, ((side - crop_w) // 2, (side - crop_h) // 2))
    return np.asarray(canvas.resize((size, size), resample))


def crop_image(gray: np.ndarray, bbox, size: int = 512) -> np.ndarray:
    return crop_pad_resize(gray, bbox, size, Image.BILINEAR).astype(np.uint8)


def crop_mask(mask: np.ndarray, bbox, size: int = 512) -> np.ndarray:
    """Binary {0,1} mask in, binary {0,1} mask out (nearest-neighbour)."""
    scaled = (np.asarray(mask) > 0).astype(np.uint8) * 255
    return (crop_pad_resize(scaled, bbox, size, Image.NEAREST) > 127).astype(np.uint8)


def preprocess_array(gray: np.ndarray, size: int = 512, pad_frac: float = 0.02):
    if gray.dtype != np.uint8:
        raise TypeError(f"expected uint8 grayscale, got {gray.dtype}")
    bbox = breast_bbox(gray, pad_frac=pad_frac)
    return crop_image(gray, bbox, size=size), bbox


def to_model_input(processed: np.ndarray) -> np.ndarray:
    """uint8 HxW -> float32 3xHxW, replicated to RGB and ImageNet-normalised."""
    x = np.repeat((processed.astype(np.float32) / 255.0)[None], 3, axis=0)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def register_masks(
    mask_files: Iterable[str | Path],
    full_shape: tuple[int, int],
    *,
    size_tolerance: float = 0.03,
    binary_min: float = 0.60,
) -> np.ndarray | None:
    """Union of full-size ROI masks that match the mammogram and look binary."""
    full_h, full_w = full_shape
    union = np.zeros((full_h, full_w), np.uint8)
    found = False
    for path in mask_files:
        arr = load_gray(path)
        h, w = arr.shape
        if abs(h - full_h) / max(full_h, 1) > size_tolerance or abs(w - full_w) / max(full_w, 1) > size_tolerance:
            continue
        if float(np.mean((arr < 20) | (arr > 235))) < binary_min:
            continue
        if (h, w) != (full_h, full_w):
            arr = np.asarray(Image.fromarray(arr).resize((full_w, full_h), Image.NEAREST))
        mask = arr > 127
        if mask.mean() > 0.5:
            mask = ~mask
        if mask.sum() == 0:
            continue
        union = np.maximum(union, mask.astype(np.uint8))
        found = True
    return union if found and union.sum() > 0 else None
