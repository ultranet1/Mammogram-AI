"""Preprocessed image and mask cache, keyed by the preprocessing config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from mammo_model.config import PreprocessConfig
from mammo_model.data.cbis_ddsm import image_files_for, split_joined
from mammo_model.preprocessing import breast_bbox, crop_image, crop_mask, load_gray, register_masks


@dataclass(frozen=True)
class CacheLayout:
    root: Path

    @classmethod
    def for_config(cls, cache_root: str | Path, cfg: PreprocessConfig) -> "CacheLayout":
        layout = cls(Path(cache_root) / f"cbis_{cfg.cache_key()}")
        for sub in ("img", "mask_b", "mask_m"):
            (layout.root / sub).mkdir(parents=True, exist_ok=True)
        return layout

    @staticmethod
    def _name(sid: str) -> str:
        return sid.replace("|", "_") + ".png"

    def image(self, sid: str) -> Path:
        return self.root / "img" / self._name(sid)

    def benign_mask(self, sid: str) -> Path:
        return self.root / "mask_b" / self._name(sid)

    def malignant_mask(self, sid: str) -> Path:
        return self.root / "mask_m" / self._name(sid)

    def true_class_mask(self, sid: str, label: int) -> Path:
        return self.malignant_mask(sid) if int(label) == 1 else self.benign_mask(sid)


def build_cache(
    df: pd.DataFrame,
    layout: CacheLayout,
    image_root: str | Path,
    cfg: PreprocessConfig,
    desc: str = "cache",
) -> pd.DataFrame:
    """Write cropped images and class masks; return df with mask-availability columns."""
    records = []
    for row in tqdm(df.itertuples(), total=len(df), desc=desc):
        sid = row.sample_id
        paths = (layout.image(sid), layout.benign_mask(sid), layout.malignant_mask(sid))
        if not all(p.exists() for p in paths):
            gray = load_gray(row.full_image)
            bbox = breast_bbox(gray, pad_frac=cfg.crop_pad_frac)
            Image.fromarray(crop_image(gray, bbox, cfg.image_size)).save(paths[0])
            for field, out in ((row.benign_roi, paths[1]), (row.malignant_roi, paths[2])):
                files = [f for mp in split_joined(field) for f in image_files_for(mp, image_root)]
                full = register_masks(
                    files, gray.shape,
                    size_tolerance=cfg.mask_size_tolerance, binary_min=cfg.mask_binary_min,
                )
                mask = crop_mask(full, bbox, cfg.image_size) if full is not None else np.zeros(
                    (cfg.image_size, cfg.image_size), np.uint8)
                Image.fromarray((mask * 255).astype(np.uint8)).save(out)
        records.append({
            "sample_id": sid,
            "has_benign_mask": bool(np.asarray(Image.open(paths[1])).sum() > 0),
            "has_malignant_mask": bool(np.asarray(Image.open(paths[2])).sum() > 0),
        })
    out = df.merge(pd.DataFrame(records), on="sample_id")
    out["has_trueclass_mask"] = np.where(out.label == 1, out.has_malignant_mask, out.has_benign_mask)
    return out


def mask_coverage(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, d in frames.items():
        rows.append({
            "split": name,
            "n": len(d),
            "true_class_cov": float(d.has_trueclass_mask.mean()),
            "benign_cov": float(d[d.label == 0].has_benign_mask.mean()),
            "malignant_cov": float(d[d.label == 1].has_malignant_mask.mean()),
        })
    return pd.DataFrame(rows)
