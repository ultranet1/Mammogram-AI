"""Classification and localisation metrics, threshold and lambda selection, bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)

from mammo_model.data.cache import CacheLayout
from mammo_model.preprocessing import to_model_input

# ---------------------------------------------------------------- classification


def classification_metrics(y_true, probability, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    two = len(np.unique(y_true)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)) if two else np.nan,
        "pr_auc": float(average_precision_score(y_true, probability)) if two else np.nan,
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold_grid(y_true, probability, start: float = 0.05, stop: float = 0.95, steps: int = 91) -> float:
    """Highest Youden J on a fixed grid; the rule notebooks 06, 07 and 08 used."""
    best_threshold, best_j = 0.5, -np.inf
    for threshold in np.linspace(start, stop, steps):
        m = classification_metrics(y_true, probability, threshold)
        j = m["sensitivity"] + m["specificity"] - 1
        if j > best_j:
            best_threshold, best_j = float(threshold), float(j)
    return best_threshold


def select_threshold_youden(y_true, probability) -> float:
    """Youden J over the ROC curve's own thresholds; the rule notebooks 09-11 used."""
    fpr, tpr, thresholds = roc_curve(y_true, probability)
    valid = np.isfinite(thresholds)
    youden = tpr[valid] - fpr[valid]
    return float(thresholds[valid][int(np.argmax(youden))])


def select_lambda(val_table: pd.DataFrame, auc_tolerance: float = 0.01) -> float:
    """Project rule."""
    auc0 = float(val_table.loc[val_table["lambda"] == 0.0, "val_auc"].iloc[0])
    eligible = val_table[val_table.val_auc >= auc0 - auc_tolerance].dropna(subset=["val_pointing_game", "val_pixel_ap"])
    if eligible.empty:
        raise ValueError("No eligible lambda after the validation-AUC filter")
    best = eligible.sort_values(["val_pointing_game", "val_pixel_ap", "lambda"], ascending=[False, False, True]).iloc[0]
    return float(best["lambda"])


def ppv_npv(sensitivity: float, specificity: float, prevalence: float) -> tuple[float, float]:
    ppv = sensitivity * prevalence / (sensitivity * prevalence + (1 - specificity) * (1 - prevalence) + 1e-12)
    npv = specificity * (1 - prevalence) / ((1 - sensitivity) * prevalence + specificity * (1 - prevalence) + 1e-12)
    return ppv, npv

# ---------------------------------------------------------------- bootstrap


def _by_patient(frame: pd.DataFrame, patient_col: str):
    groups = {pid: g for pid, g in frame.groupby(patient_col)}
    return groups, np.asarray(list(groups))


def patient_bootstrap_metrics(predictions: pd.DataFrame, threshold: float, *, n_boot: int = 1000, seed: int = 42,
                              label_col: str = "y_true", score_col: str = "p_malignant",
                              patient_col: str = "patient_id") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups, pids = _by_patient(predictions, patient_col)
    rows = []
    for _ in range(n_boot):
        boot = pd.concat([groups[p] for p in rng.choice(pids, len(pids), replace=True)], ignore_index=True)
        if boot[label_col].nunique() < 2:
            continue
        m = classification_metrics(boot[label_col], boot[score_col], threshold)
        rows.append({k: m[k] for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "balanced_acc", "f1")})
    return pd.DataFrame(rows)


def paired_auc_delta(pred_a: pd.DataFrame, pred_b: pd.DataFrame, *, n_boot: int = 1000, seed: int = 42,
                     score_col: str = "p_malignant") -> dict:
    """Patient-level paired bootstrap of AUC(A) - AUC(B) on the same images."""
    merged = pred_a.rename(columns={score_col: "a"}).merge(
        pred_b[["sample_id", score_col]].rename(columns={score_col: "b"}), on="sample_id")
    if len(merged) != len(pred_a) or len(merged) != len(pred_b):
        raise ValueError("Paired frames must contain identical sample IDs")
    observed = roc_auc_score(merged.y_true, merged.a) - roc_auc_score(merged.y_true, merged.b)
    rng = np.random.default_rng(seed)
    groups, pids = _by_patient(merged, "patient_id")
    diffs = []
    for _ in range(n_boot):
        boot = pd.concat([groups[p] for p in rng.choice(pids, len(pids), replace=True)], ignore_index=True)
        if boot.y_true.nunique() < 2:
            continue
        diffs.append(roc_auc_score(boot.y_true, boot.a) - roc_auc_score(boot.y_true, boot.b))
    if not diffs:
        return {"delta": float(observed), "ci_lo": np.nan, "ci_hi": np.nan, "n_boot": 0}
    diffs = np.asarray(diffs)
    return {"delta": float(observed), "ci_lo": float(np.nanquantile(diffs, 0.025)),
            "ci_hi": float(np.nanquantile(diffs, 0.975)), "n_boot": len(diffs)}


def paired_mean_delta(frame_a: pd.DataFrame, frame_b: pd.DataFrame, column: str, *, n_boot: int = 1000, seed: int = 42) -> dict:
    """Patient-level paired bootstrap of mean(A) - mean(B) for a per-case metric."""
    merged = frame_a[["sample_id", "patient_id", column]].rename(columns={column: "a"}).merge(
        frame_b[["sample_id", column]].rename(columns={column: "b"}), on="sample_id").dropna()
    rng = np.random.default_rng(seed)
    groups, pids = _by_patient(merged, "patient_id")
    diffs = np.array([
        (lambda boot: (boot.a - boot.b).mean())(
            pd.concat([groups[p] for p in rng.choice(pids, len(pids), replace=True)], ignore_index=True))
        for _ in range(n_boot)
    ])
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    return {"metric": column, "delta": float((merged.a - merged.b).mean()), "ci_lo": lo, "ci_hi": hi,
            "significant": bool(lo > 0 or hi < 0)}

# ---------------------------------------------------------------- localisation


def localisation_metrics(cam: np.ndarray, mask: np.ndarray) -> dict:
    """Pointing game, pixel ROC-AUC and AP, Dice at 0.5, and the chance level for one case."""
    mask = mask.astype(bool)
    if mask.sum() == 0:
        raise ValueError("ROI mask is empty")
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    both = 0 < mask.sum() < mask.size
    predicted = cam >= 0.5
    denom = predicted.sum() + mask.sum()
    return {
        "pointing_game": int(mask[peak]),
        "pixel_auc": float(roc_auc_score(mask.ravel(), cam.ravel())) if both else np.nan,
        "pixel_ap": float(average_precision_score(mask.ravel(), cam.ravel())) if both else np.nan,
        "dice": float(2 * np.logical_and(predicted, mask).sum() / denom) if denom else 0.0,
        "chance": float(mask.mean()),
    }


@torch.no_grad()
def class_cam(model, image: np.ndarray, cls: int, device, size: int = 128) -> np.ndarray:
    """Min-max normalised CAM for one class at size x size, from a uint8 cached image."""
    x = torch.from_numpy(to_model_input(image)).unsqueeze(0).to(device)
    _, cam = model(x, return_cam=True)
    c = F.interpolate(cam[:, cls:cls + 1].float(), size=(size, size), mode="bilinear", align_corners=False)
    c = c.squeeze().cpu().numpy()
    c = c - c.min()
    return c / c.max() if c.max() > 0 else c


def localisation_per_case(model, df: pd.DataFrame, layout: CacheLayout, device, size: int = 128) -> pd.DataFrame:
    """True-class CAM against the true-class mask, for every image that has one."""
    model.eval()
    rows = []
    for r in df[df.has_trueclass_mask].itertuples():
        image = np.asarray(Image.open(layout.image(r.sample_id)).convert("L"), dtype=np.uint8)
        mask = np.asarray(Image.open(layout.true_class_mask(r.sample_id, r.label)).convert("L")
                          .resize((size, size), Image.NEAREST)) > 127
        if mask.sum() == 0:
            continue
        cam = class_cam(model, image, int(r.label), device, size)
        rows.append({"sample_id": r.sample_id, "patient_id": str(r.patient_id), "label": int(r.label),
                     **localisation_metrics(cam, mask)})
    return pd.DataFrame(rows)


def summarise_localisation(per_case: pd.DataFrame) -> dict[str, dict]:
    """Means over all, malignant and benign cases, as the project tables report them."""
    out = {}
    for name, sub in (("all", per_case), ("malignant", per_case[per_case.label == 1]),
                      ("benign", per_case[per_case.label == 0])):
        def mean(col):
            vals = sub[col].dropna() if col in sub else pd.Series(dtype=float)
            return float(vals.mean()) if len(vals) else np.nan
        out[name] = {"n": int(len(sub)), "pointing_game": mean("pointing_game"), "pg_chance": mean("chance"),
                     "pixel_auc": mean("pixel_auc"), "pixel_ap": mean("pixel_ap"), "dice@0.5": mean("dice")}
    return out
