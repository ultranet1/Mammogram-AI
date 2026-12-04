"""Golden tests: the package must reproduce the project's saved numbers from its saved predictions."""

import json

import pandas as pd
import pytest

from mammo_model.evaluation import (
    classification_metrics,
    paired_auc_delta,
    paired_mean_delta,
    select_lambda,
    select_threshold_grid,
    summarise_localisation,
)

from .conftest import RESULTS

ROI = RESULTS / "06_ROI_Attention"


@pytest.mark.parametrize("folder", ["06_ROI_Attention", "08_ConvNeXt_ROI"])
def test_threshold_selection_reproduces_saved_thresholds(folder):
    saved = json.loads((RESULTS / folder / "selected_thresholds.json").read_text())
    for lam in ("0.0", "0.1", "0.5", "1.0"):
        vp = pd.read_csv(RESULTS / folder / f"validation_predictions_lambda{lam}.csv")
        assert select_threshold_grid(vp.y_true, vp.p_malignant) == pytest.approx(saved[lam], abs=1e-9)


@pytest.mark.parametrize("folder", ["06_ROI_Attention", "08_ConvNeXt_ROI"])
def test_lambda_selection_reproduces_saved_choice(folder):
    table = pd.read_csv(RESULTS / folder / "validation_by_lambda.csv")
    saved = json.loads((RESULTS / folder / "selected_lambda.json").read_text())["selected_lambda"]
    assert select_lambda(table, 0.01) == saved


@pytest.mark.parametrize("tag,lam,pred_file", [
    ("control_lambda0", "0.0", "test_pred_control_lambda0.csv"),
    ("selected", "0.5", "test_pred_selected.csv"),
])
def test_locked_test_classification_reproduces_table(tag, lam, pred_file):
    threshold = json.loads((ROI / "selected_thresholds.json").read_text())[lam]
    pred = pd.read_csv(ROI / pred_file)
    got = classification_metrics(pred.y_true, pred.p_malignant, threshold)
    want = pd.read_csv(ROI / "classification_test.csv").set_index("model").loc[tag]
    for col in ("roc_auc", "pr_auc", "sensitivity", "specificity", "balanced_acc", "f1"):
        assert got[col] == pytest.approx(want[col], abs=1e-9), col


@pytest.mark.parametrize("tag,per_case", [
    ("control_lambda0", "localisation_per_case_control.csv"),
    ("selected", "localisation_per_case_selected.csv"),
])
def test_localisation_summary_reproduces_table(tag, per_case):
    summary = summarise_localisation(pd.read_csv(ROI / per_case))
    table = pd.read_csv(ROI / "localisation_test.csv")
    for subset in ("all", "malignant", "benign"):
        want = table[(table.model == tag) & (table.subset == subset)].iloc[0]
        got = summary[subset]
        assert got["n"] == want["n"]
        for col in ("pointing_game", "pixel_auc", "pixel_ap", "dice@0.5"):
            assert got[col] == pytest.approx(want[col], abs=1e-9), (subset, col)


def test_paired_localisation_bootstrap_reproduces_saved_cis():
    selected = pd.read_csv(ROI / "localisation_per_case_selected.csv")
    control = pd.read_csv(ROI / "localisation_per_case_control.csv")
    saved = pd.read_csv(ROI / "paired_localisation_bootstrap.csv").set_index("metric")
    for metric in ("pointing_game", "pixel_ap", "dice"):
        got = paired_mean_delta(selected, control, metric, n_boot=1000, seed=42)
        for key in ("delta", "ci_lo", "ci_hi"):
            assert got[key] == pytest.approx(saved.loc[metric, key], abs=1e-12), (metric, key)
        assert got["significant"] == bool(saved.loc[metric, "significant"])


def test_paired_auc_delta_matches_project_table():
    selected = pd.read_csv(ROI / "test_pred_selected.csv")
    control = pd.read_csv(ROI / "test_pred_control_lambda0.csv")
    got = paired_auc_delta(selected, control, n_boot=1000, seed=42)
    # Table 4: ResNet-50 delta AUC +0.004 [-0.022, +0.030]
    assert got["delta"] == pytest.approx(0.0037, abs=5e-4)
    assert got["ci_lo"] == pytest.approx(-0.022, abs=5e-4)
    assert got["ci_hi"] == pytest.approx(0.030, abs=5e-4)
