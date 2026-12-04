"""Patient-level split manifests: the only source of train/validation/test."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

SPLITS = ("train", "validation", "locked_test")
_ALIASES = {"val": "validation", "valid": "validation", "test": "locked_test"}


def load_split(path: str | Path) -> pd.DataFrame:
    """Read sample_id/patient_id/split only."""
    split = pd.read_csv(path)
    missing = {"sample_id", "split"} - set(split.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    split["split"] = split["split"].astype(str).str.strip().str.lower().replace(_ALIASES)
    bad = set(split["split"]) - set(SPLITS)
    if bad:
        raise ValueError(f"Unknown split names in {path}: {sorted(bad)}")
    if split["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id in {path}")
    cols = ["sample_id", "split"] + (["patient_id"] if "patient_id" in split.columns else [])
    return split[cols]


def split_hash(split: pd.DataFrame) -> str:
    lines = sorted(f"{sid},{s}" for sid, s in zip(split["sample_id"], split["split"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def assert_patient_disjoint(*frames: pd.DataFrame) -> None:
    for i, a in enumerate(frames):
        for b in frames[i + 1:]:
            shared = set(a["patient_id"]) & set(b["patient_id"])
            if shared:
                raise AssertionError(f"{len(shared)} patients appear in two splits, e.g. {sorted(shared)[:3]}")


def apply_split(development: pd.DataFrame, locked_test: pd.DataFrame, split: pd.DataFrame):
    """Assign the official-train images to train/validation exactly as the manifest says."""
    by_split = {name: set(split.loc[split["split"] == name, "sample_id"]) for name in SPLITS}
    train = development[development.sample_id.isin(by_split["train"])].reset_index(drop=True)
    val = development[development.sample_id.isin(by_split["validation"])].reset_index(drop=True)

    unassigned = set(development.sample_id) - by_split["train"] - by_split["validation"]
    if unassigned:
        raise AssertionError(f"{len(unassigned)} development images are not in the manifest, e.g. {sorted(unassigned)[:3]}")
    if len(train) != len(by_split["train"]) or len(val) != len(by_split["validation"]):
        raise AssertionError(
            f"Manifest lists {len(by_split['train'])}/{len(by_split['validation'])} train/validation images "
            f"but {len(train)}/{len(val)} were found under DATA_ROOT"
        )
    if by_split["locked_test"] and by_split["locked_test"] != set(locked_test.sample_id):
        raise AssertionError("Locked-test images under DATA_ROOT do not match the manifest")
    for frame in (train, val, locked_test):
        if frame.sample_id.duplicated().any():
            raise AssertionError("Duplicate sample_id within a split")
    assert_patient_disjoint(train, val, locked_test)
    return train, val, locked_test.reset_index(drop=True)
