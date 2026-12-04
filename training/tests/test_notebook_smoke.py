"""Run the end-to-end notebook on synthetic data (the CI smoke run)."""

import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "mammo_end_to_end.ipynb"


def test_notebook_smoke_run_publishes_a_model(tmp_path):
    papermill = pytest.importorskip("papermill")
    papermill.execute_notebook(
        str(NOTEBOOK), str(tmp_path / "out.ipynb"), cwd=str(NOTEBOOK.parent), log_output=False, progress_bar=False,
        parameters={"SMOKE": True, "OUTPUT_ROOT": str(tmp_path / "outputs"), "MODEL_REPOSITORY": str(tmp_path / "repo")},
    )
    card = json.loads((tmp_path / "repo" / "resnet_cam2" / "1" / "model_card.json").read_text())
    assert card["export_max_abs_diff"] <= 1e-4 and card["experiment"].endswith("(smoke)")
    run = next((tmp_path / "outputs").glob("smoke_*"))
    for name in ("classification_test.csv", "localisation_test.csv", "paired_localisation_bootstrap.csv", "failure_case_panel.png"):
        assert (run / name).exists(), name
