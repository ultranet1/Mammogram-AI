"""Synthetic data for tests and the notebook's CI smoke run (CBIS-DDSM cannot be redistributed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CSV_COLUMNS = [
    "patient_id", "breast_density", "left or right breast", "image view", "abnormality id",
    "abnormality type", "mass shape", "mass margins", "assessment", "pathology", "subtlety",
    "image file path", "cropped image file path", "ROI mask file path",
]


def make_phantom(h: int = 900, w: int = 600, seed: int = 0, lesion: tuple[float, float, float] = (0.35, 0.45, 0.05),
                 lesion_value: int = 220) -> np.ndarray:
    """Left-facing breast-shaped ellipse with a bright round lesion on a black background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    breast = ((xx / (0.75 * w)) ** 2 + ((yy - h / 2) / (0.42 * h)) ** 2) <= 1.0
    img = np.zeros((h, w), dtype=np.float32)
    img[breast] = 110 + 30 * rng.random(int(breast.sum()))
    cx, cy, r = lesion
    img[((xx - cx * w) ** 2 + (yy - cy * h) ** 2) <= (r * w) ** 2] = lesion_value
    return img.clip(0, 255).astype(np.uint8)


def lesion_mask(h: int, w: int, lesion: tuple[float, float, float]) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy, r = lesion
    return (((xx - cx * w) ** 2 + (yy - cy * h) ** 2) <= (r * w) ** 2).astype(np.uint8)


def make_synthetic_cbis(root: str | Path, n_train_patients: int = 16, n_test_patients: int = 6,
                        size: tuple[int, int] = (360, 240), seed: int = 0) -> dict[str, Path]:
    """Write CBIS-DDSM-shaped CSVs, JPEG folders by UID, ROI masks and a split manifest."""
    root = Path(root)
    image_root = root / "jpeg"
    image_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = size
    counter = [0]

    def uid() -> str:
        counter[0] += 1
        return f"1.3.6.1.4.1.9590.100.1.2.{seed}{counter[0]:06d}"

    def write(folder_uid: str, name: str, arr: np.ndarray) -> None:
        folder = image_root / folder_uid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(folder / name, quality=95)

    def rows_for(prefix: str, patients: range, split_rng) -> list[dict]:
        rows = []
        for p in patients:
            pid = f"P_{p:05d}"
            malignant = bool(split_rng.random() < 0.5)
            for side in ("LEFT", "RIGHT"):
                for view in ("CC", "MLO"):
                    lesion = (float(split_rng.uniform(0.25, 0.5)), float(split_rng.uniform(0.3, 0.7)), 0.06)
                    img = make_phantom(h, w, seed=int(split_rng.integers(1 << 30)), lesion=lesion,
                                       lesion_value=235 if malignant else 165)
                    full_uid, mask_uid = uid(), uid()
                    write(full_uid, "1-1.jpg", img)
                    mask = lesion_mask(h, w, lesion) * 255
                    write(mask_uid, "1-2.jpg", mask.astype(np.uint8))
                    write(mask_uid, "1-1.jpg", img[: h // 4, : w // 4])          # cropped patch, must be ignored
                    stem = f"{prefix}_{pid}_{side}_{view}"
                    rows.append({
                        "patient_id": pid, "breast_density": int(split_rng.integers(1, 5)),
                        "left or right breast": side, "image view": view, "abnormality id": 1,
                        "abnormality type": "mass", "mass shape": "IRREGULAR" if malignant else "OVAL",
                        "mass margins": "SPICULATED" if malignant else "CIRCUMSCRIBED",
                        "assessment": 4 if malignant else 3,
                        "pathology": "MALIGNANT" if malignant else "BENIGN", "subtlety": 3,
                        "image file path": f"{stem}/1.3.6.1.4.1.9590.100.1.2.0/{full_uid}/000000.dcm",
                        "cropped image file path": f"{stem}_1/1.3.6.1.4.1.9590.100.1.2.0/{mask_uid}/000000.dcm",
                        "ROI mask file path": f"{stem}_1/1.3.6.1.4.1.9590.100.1.2.0/{mask_uid}/000001.dcm",
                    })
        return rows

    train_rows = rows_for("Mass-Training", range(1, n_train_patients + 1), rng)
    test_rows = rows_for("Mass-Test", range(1001, 1001 + n_test_patients), rng)
    train_csv, test_csv = root / "mass_case_description_train_set.csv", root / "mass_case_description_test_set.csv"
    pd.DataFrame(train_rows, columns=CSV_COLUMNS).to_csv(train_csv, index=False)
    pd.DataFrame(test_rows, columns=CSV_COLUMNS).to_csv(test_csv, index=False)

    def manifest_rows(rows, split_of):
        seen = {}
        for r in rows:
            sid = f"{r['patient_id']}|{r['left or right breast']}|{r['image view']}"
            seen[sid] = {"sample_id": sid, "patient_id": r["patient_id"],
                         "label": int(r["pathology"] == "MALIGNANT"), "split": split_of(r["patient_id"])}
        return list(seen.values())

    dev_patients = sorted({r["patient_id"] for r in train_rows})
    val_patients = set(dev_patients[:: 4])            # every fourth patient -> validation
    manifest = pd.DataFrame(
        manifest_rows(train_rows, lambda pid: "validation" if pid in val_patients else "train")
        + manifest_rows(test_rows, lambda _pid: "locked_test"))
    manifest_path = root / "split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return {"root": root, "image_root": image_root, "train_csv": train_csv, "test_csv": test_csv, "manifest": manifest_path}
