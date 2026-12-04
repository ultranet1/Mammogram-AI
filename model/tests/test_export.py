import json

import torch

from mammo_model.export import publish
from mammo_model.inference import prepare
from mammo_model.testing import make_phantom

from .test_preprocessing_and_model import _png


def test_publish_exports_verifies_and_versions(model, checkpoint, tmp_path):
    inputs = [prepare(_png(make_phantom(seed=s))).tensor for s in range(2)]
    v1, folder = publish(tmp_path, model, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.29,
                         image_size=512, crop_pad_frac=0.02, parity_inputs=inputs, checkpoint=checkpoint)
    card = json.loads((folder / "model_card.json").read_text())
    assert v1 == 1 and card["threshold"] == 0.29 and card["export_max_abs_diff"] <= 1e-4
    assert (tmp_path / "resnet_cam2" / "config.pbtxt").read_text().count("version_policy: { all { } }") == 1

    exported = torch.jit.load(str(folder / "model.pt"))
    logits, cam = exported(torch.from_numpy(inputs[0]))
    assert tuple(logits.shape) == (1, 2) and tuple(cam.shape) == (1, 2, 16, 16)

    v2, _ = publish(tmp_path, model, architecture="resnet50_cam2", roi_lambda=0.5, threshold=0.3,
                    image_size=512, crop_pad_frac=0.02, parity_inputs=inputs[:1])
    assert v2 == 2
