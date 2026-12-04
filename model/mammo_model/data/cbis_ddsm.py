"""CBIS-DDSM metadata."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
KEY_COLUMNS = ["patient_id", "left or right breast", "image view"]


def uid_from(metadata_path: str) -> str:
    """CBIS-DDSM paths end in .../<series UID>/<file>; the JPEG export is foldered by that UID."""
    return str(metadata_path).replace("\\", "/").strip().split("/")[-2]


def image_files_for(metadata_path: str, image_root: str | Path) -> list[str]:
    folder = Path(image_root) / uid_from(metadata_path)
    if not folder.is_dir():
        return []
    return [str(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]


def first_image(metadata_path: str, image_root: str | Path) -> str | None:
    files = image_files_for(metadata_path, image_root)
    return files[0] if files else None


def join_unique(values: Iterable) -> str:
    out: list[str] = []
    for value in values:
        if isinstance(value, str) and value and value != "nan" and value not in out:
            out.append(value)
    return "||".join(out)


def split_joined(field) -> list[str]:
    return [p for p in str(field).split("||") if p and p != "nan" and p != "None"]


def find_csv(data_root: str | Path, name: str) -> Path:
    for candidate in (Path(data_root) / name, Path(data_root) / "csv" / name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found under {data_root} or {data_root}/csv")


def sample_id(df: pd.DataFrame) -> pd.Series:
    return (
        df["patient_id"].astype(str)
        + "|" + df["left or right breast"].astype(str)
        + "|" + df["image view"].astype(str)
    )


def _joined_set(values) -> str:
    return "; ".join(sorted(set(map(str, values))))


def build_image_table(
    case_csv: str | Path,
    image_root: str | Path,
    allowed_pathologies: Iterable[str] = ("BENIGN", "BENIGN_WITHOUT_CALLBACK", "MALIGNANT"),
) -> pd.DataFrame:
    """One row per mammogram (patient, side, view) from lesion-level rows."""
    raw = pd.read_csv(case_csv)
    pathology = raw["pathology"].dropna().astype(str).str.upper()
    unexpected = set(pathology) - set(allowed_pathologies)
    if unexpected:
        raise ValueError(f"Unexpected pathology values in {case_csv}: {sorted(unexpected)}")

    raw["is_malignant_abn"] = raw["pathology"].astype(str).str.upper() == "MALIGNANT"
    raw["full_image"] = raw["image file path"].apply(lambda p: first_image(p, image_root))
    raw["roi_b"] = np.where(~raw["is_malignant_abn"], raw["ROI mask file path"], None)
    raw["roi_m"] = np.where(raw["is_malignant_abn"], raw["ROI mask file path"], None)

    df = (
        raw.dropna(subset=["full_image"])
        .groupby(KEY_COLUMNS, as_index=False)
        .agg(
            full_image=("full_image", "first"),
            label=("is_malignant_abn", "max"),
            n_abn=("is_malignant_abn", "size"),
            n_malignant_abn=("is_malignant_abn", "sum"),
            benign_roi=("roi_b", join_unique),
            malignant_roi=("roi_m", join_unique),
            breast_density=("breast_density", "first"),
            assessment=("assessment", _joined_set),
            mass_shape=("mass shape", _joined_set),
            mass_margins=("mass margins", _joined_set),
        )
    )
    df["label"] = df["label"].astype(int)
    df["mixed_pathology"] = ((df.n_malignant_abn > 0) & (df.n_malignant_abn < df.n_abn)).astype(int)
    df["sample_id"] = sample_id(df)
    return df.reset_index(drop=True)
