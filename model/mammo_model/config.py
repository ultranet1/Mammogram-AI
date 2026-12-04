"""Experiment configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    train_csv: str = "mass_case_description_train_set.csv"
    test_csv: str = "mass_case_description_test_set.csv"
    image_subdir: str = "jpeg"
    split_manifest: str = "training/manifests/cbis_ddsm_roi_attention_split.csv"
    allowed_pathologies: list[str] = ["BENIGN", "BENIGN_WITHOUT_CALLBACK", "MALIGNANT"]


class PreprocessConfig(_Strict):
    image_size: int = 512
    crop_pad_frac: float = 0.02
    mask_size_tolerance: float = 0.03
    mask_binary_min: float = 0.60

    def cache_key(self) -> str:
        """Short hash: a changed preprocessing setting gets a fresh cache."""
        payload = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


class ModelConfig(_Strict):
    architecture: Literal["resnet50_cam2", "convnext_tiny_cam2"] = "resnet50_cam2"
    pretrained: bool = True
    finetune_prefixes: list[str] = ["features.7"]


class TrainConfig(_Strict):
    seed: int = 42
    batch_size: int = 8
    num_workers: int = 0
    head_epochs: int = 4
    finetune_epochs: int = 15
    patience: int = 5
    head_lr: float = 1e-3
    finetune_lr: float = 1e-5
    weight_decay: float = 1e-4
    lambdas: list[float] = [0.0, 0.1, 0.5, 1.0]
    supervision_size: int = 128
    augment: bool = True


class SelectionConfig(_Strict):
    lambda_auc_tolerance: float = 0.01
    threshold_grid_start: float = 0.05
    threshold_grid_stop: float = 0.95
    threshold_grid_steps: int = 91


class EvaluationConfig(_Strict):
    bootstrap_resamples: int = 1000
    auc_noninferiority_margin: float = 0.01
    min_true_class_mask_coverage: float = 0.90
    screening_prevalence: float = 0.021


class ReproductionConfig(_Strict):
    reference_dir: str = "results/06_ROI_Attention"
    reference_lambda: float = 0.5
    auc_tolerance: float = 0.02
    pointing_game_tolerance: float = 0.03


class ExperimentConfig(_Strict):
    name: str = "roi_attention_resnet50"
    data: DataConfig = Field(default_factory=DataConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    reproduction: ReproductionConfig | None = Field(default_factory=ReproductionConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if "extends" in raw:
        parent = Path(path).parent / raw.pop("extends")
        raw = _deep_merge(yaml.safe_load(parent.read_text()) or {}, raw)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return ExperimentConfig.model_validate(raw)
