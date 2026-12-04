from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FIXTURES = Path(__file__).parent / "fixtures"


def checkpoint_path() -> Path | None:
    for p in (REPO / "checkpoints" / "resnet50_cam2_lambda0.5.pth",
              REPO / "streamlit_app" / "resnet50_cam2_lambda0.5.pth"):
        if p.exists():
            return p
    return None


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    path = checkpoint_path()
    if path is None:
        pytest.skip("checkpoint not available")
    return path


@pytest.fixture(scope="session")
def model(checkpoint):
    from mammo_model.models import load_checkpoint
    return load_checkpoint(checkpoint)


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    from mammo_model.testing import make_synthetic_cbis
    return make_synthetic_cbis(tmp_path_factory.mktemp("cbis"), n_train_patients=8, n_test_patients=3, seed=3)
