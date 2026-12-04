import io

import numpy as np
import pytest
import torch
from PIL import Image

from mammo_model.inference import Predictor, finalize, prepare
from mammo_model.io import UnsupportedImageError, decode_image
from mammo_model.losses import attention_loss
from mammo_model.preprocessing import breast_bbox, crop_mask, preprocess_array, register_masks
from mammo_model.testing import lesion_mask, make_phantom

from .conftest import FIXTURES

GOLDEN = np.load(FIXTURES / "streamlit_demo_parity.npz")


@pytest.mark.parametrize("seed", [0, 1])
def test_preprocessing_matches_frozen_demo(seed):
    gray = make_phantom(seed=seed, lesion=tuple(GOLDEN[f"s{seed}_lesion"]))
    processed, bbox = preprocess_array(gray)
    assert bbox == tuple(GOLDEN[f"s{seed}_bbox"])
    np.testing.assert_array_equal(processed, GOLDEN[f"s{seed}_processed"])


@pytest.mark.parametrize("seed", [0, 1])
def test_predictor_matches_frozen_demo(model, seed):
    gray = make_phantom(seed=seed, lesion=tuple(GOLDEN[f"s{seed}_lesion"]))
    reading = Predictor(model).read(_png(gray))
    np.testing.assert_allclose([reading.benign_score, reading.malignant_score], GOLDEN[f"s{seed}_scores"], atol=1e-5)
    np.testing.assert_allclose(reading.malignant_cam[::8, ::8], GOLDEN[f"s{seed}_malignant_cam_8"], atol=1e-4)
    np.testing.assert_allclose(reading.benign_cam[::8, ::8], GOLDEN[f"s{seed}_benign_cam_8"], atol=1e-4)


def test_finalize_has_no_threshold():
    prepared = prepare(_png(make_phantom()))
    reading = finalize(np.array([[0.0, 1.0]], np.float32), np.random.rand(1, 2, 16, 16).astype(np.float32), prepared)
    assert "threshold" not in reading.meta and "label" not in reading.meta
    assert reading.malignant_score == pytest.approx(1 / (1 + np.exp(-1.0)), abs=1e-6)


def test_small_and_garbage_images_rejected():
    with pytest.raises(UnsupportedImageError):
        prepare(_png(np.zeros((32, 32), np.uint8)))
    with pytest.raises(UnsupportedImageError):
        decode_image(b"definitely not an image")


def test_register_masks_ignores_cropped_patches(tmp_path):
    full = lesion_mask(300, 200, (0.4, 0.5, 0.1)) * 255
    Image.fromarray(full.astype(np.uint8)).save(tmp_path / "mask.png")
    Image.fromarray(make_phantom(80, 60)).save(tmp_path / "patch.png")
    union = register_masks([tmp_path / "patch.png", tmp_path / "mask.png"], (300, 200))
    assert union is not None and union.sum() == (full > 0).sum()
    assert register_masks([tmp_path / "patch.png"], (300, 200)) is None


def test_crop_mask_is_binary_and_aligned():
    gray = make_phantom(300, 200, lesion=(0.4, 0.5, 0.1))
    mask = lesion_mask(300, 200, (0.4, 0.5, 0.1))
    bbox = breast_bbox(gray)
    cropped = crop_mask(mask, bbox, 128)
    assert set(np.unique(cropped)) <= {0, 1} and cropped.sum() > 0


def test_attention_loss_zero_without_masks_and_positive_with():
    cam = torch.randn(2, 2, 16, 16)
    label = torch.tensor([0, 1])
    assert float(attention_loss(cam, torch.zeros(2, 1, 64, 64), label, torch.zeros(2))) == 0.0
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 20:40, 20:40] = 1
    assert float(attention_loss(cam, mask, label, torch.ones(2))) > 0


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()
