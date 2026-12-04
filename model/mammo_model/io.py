"""Decode uploaded mammograms into 8-bit grayscale."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, UnidentifiedImageError

DICOM_MAGIC_OFFSET = 128
MAX_PIXELS = 120_000_000  # full-field mammograms are ~10-40 MP


class UnsupportedImageError(ValueError):
    """Raised when the bytes cannot be read as a grayscale mammogram."""


@dataclass
class DecodedImage:
    gray: np.ndarray                    # uint8, HxW
    source_format: str                  # "png", "jpeg", "tiff", "dicom", ...
    bit_depth: int
    notes: list[str] = field(default_factory=list)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.gray.shape
        return w, h


def _rescale_to_u8(arr: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    arr = arr.astype(np.float64)
    lo = float(np.min(arr)) if low is None else low
    hi = float(np.max(arr)) if high is None else high
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (np.clip(arr, lo, hi) - lo) / (hi - lo) * 255.0
    return np.round(out).astype(np.uint8)


def _is_dicom(data: bytes) -> bool:
    return len(data) > DICOM_MAGIC_OFFSET + 4 and data[DICOM_MAGIC_OFFSET:DICOM_MAGIC_OFFSET + 4] == b"DICM"


def _decode_dicom(data: bytes) -> DecodedImage:
    try:
        import pydicom
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise UnsupportedImageError("DICOM support needs the 'pydicom' package") from exc

    ds = pydicom.dcmread(io.BytesIO(data))
    try:
        arr = ds.pixel_array
    except Exception as exc:
        raise UnsupportedImageError(f"Could not read DICOM pixel data: {exc}") from exc
    if arr.ndim != 2:
        raise UnsupportedImageError("Only single-frame grayscale DICOM is supported")
    if arr.size > MAX_PIXELS:
        raise UnsupportedImageError(f"Image has {arr.size:,} pixels; the limit is {MAX_PIXELS:,}")

    notes = []
    arr = apply_modality_lut(arr, ds)
    if "WindowCenter" in ds or "VOILUTSequence" in ds:
        arr = apply_voi_lut(arr, ds)
        notes.append("Applied the DICOM VOI LUT / window")
    gray = _rescale_to_u8(arr)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        gray = 255 - gray
        notes.append("Inverted MONOCHROME1 so tissue is bright")
    return DecodedImage(gray, "dicom", int(getattr(ds, "BitsStored", 16)), notes)


def decode_image(data: bytes) -> DecodedImage:
    """Bytes of a PNG, JPEG, TIFF, BMP or DICOM file -> 8-bit grayscale."""
    if not data:
        raise UnsupportedImageError("The file is empty")
    if _is_dicom(data):
        return _decode_dicom(data)

    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise UnsupportedImageError(f"Image has {img.width * img.height:,} pixels; the limit is {MAX_PIXELS:,}")
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise UnsupportedImageError("Not a readable image (use PNG, JPEG, TIFF or DICOM)") from exc

    fmt = (img.format or "unknown").lower()
    notes: list[str] = []
    if getattr(img, "n_frames", 1) > 1:
        notes.append("Multi-page file: only the first page was used")

    if img.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        arr = np.asarray(img)
        # 0.5th-99.5th percentile window keeps tissue contrast in 16-bit scans.
        lo, hi = np.percentile(arr, [0.5, 99.5])
        gray = _rescale_to_u8(arr, float(lo), float(hi))
        notes.append("Windowed a high-bit-depth image to 8 bits (0.5-99.5 percentile)")
        return DecodedImage(gray, fmt, 16, notes)

    if img.mode not in {"L", "1"}:
        if img.mode in {"RGB", "RGBA", "P", "LA"}:
            rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            if np.abs(rgb[..., 0] - rgb[..., 1]).max() > 8 or np.abs(rgb[..., 1] - rgb[..., 2]).max() > 8:
                notes.append("Colour image converted to grayscale: mammograms are normally grayscale")
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    return DecodedImage(gray, fmt, 8, notes)
