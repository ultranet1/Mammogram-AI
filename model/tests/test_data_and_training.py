import numpy as np
import pandas as pd
import pytest
import torch

from mammo_model.config import ModelConfig, PreprocessConfig, TrainConfig, load_config
from mammo_model.data.cache import CacheLayout, build_cache
from mammo_model.data.cbis_ddsm import build_image_table, uid_from
from mammo_model.data.datasets import CBISDDSMDataset
from mammo_model.data.manifests import apply_split, load_split, split_hash
from mammo_model.multimodal.encoding import encode, fit_encoder
from mammo_model.training import Trainer, predict_probabilities, make_loader

from .conftest import REPO


def test_uid_from_handles_both_separators():
    assert uid_from("Mass-Training_P_00001_LEFT_CC/1.3.6/1.3.6.999/000000.dcm") == "1.3.6.999"
    assert uid_from(r"a\b\UID123\x.dcm") == "UID123"


def test_real_manifests_load_and_are_patient_disjoint():
    for name in ("cbis_ddsm_roi_attention_split.csv", "cbis_ddsm_resnet_v2_split.csv"):
        path = REPO / "training" / "manifests" / name
        if not path.exists():
            path = REPO / "manifests" / name
        split = load_split(path)
        assert set(split.split) == {"train", "validation", "locked_test"}
        patients = {s: set(split[split.split == s].patient_id) for s in ("train", "validation", "locked_test")}
        assert not patients["train"] & patients["validation"]
        assert not patients["train"] & patients["locked_test"]
        assert len(split_hash(split)) == 16


@pytest.fixture(scope="module")
def prepared(synthetic, tmp_path_factory):
    cfg = PreprocessConfig(image_size=64)
    dev = build_image_table(synthetic["train_csv"], synthetic["image_root"])
    test = build_image_table(synthetic["test_csv"], synthetic["image_root"])
    train, val, test = apply_split(dev, test, load_split(synthetic["manifest"]))
    layout = CacheLayout.for_config(tmp_path_factory.mktemp("cache"), cfg)
    frames = {n: build_cache(d, layout, synthetic["image_root"], cfg, desc=n)
              for n, d in (("train", train), ("val", val), ("test", test))}
    return layout, frames


def test_image_table_and_cache(prepared):
    layout, frames = prepared
    for df in frames.values():
        assert df.has_trueclass_mask.all()            # every synthetic image has its class mask
        assert (df.label == 1).any() and (df.label == 0).any()
    sid = frames["train"].sample_id.iloc[0]
    assert layout.image(sid).exists()


def test_cache_key_changes_with_settings():
    assert PreprocessConfig(image_size=64).cache_key() != PreprocessConfig(image_size=128).cache_key()


def test_trainer_runs_and_attention_loss_is_logged(prepared):
    layout, frames = prepared
    train_cfg = TrainConfig(batch_size=4, head_epochs=1, finetune_epochs=1, lambdas=[0.5], supervision_size=32)
    trainer = Trainer(ModelConfig(pretrained=False), train_cfg, CBISDDSMDataset(frames["train"], layout, train=True),
                      CBISDDSMDataset(frames["val"], layout), torch.device("cpu"))
    result = trainer.train_lambda(0.5)
    assert len(result.history) == 2 and np.isfinite(result.history.att_loss).all()
    preds = predict_probabilities(result.model, make_loader(CBISDDSMDataset(frames["test"], layout), 4, shuffle=False),
                                  torch.device("cpu"))
    assert len(preds) == len(frames["test"]) and preds.p_malignant.between(0, 1).all()


def test_config_files_validate():
    for name in ("roi_attention_resnet50.yaml", "roi_attention_convnext.yaml", "smoke.yaml"):
        path = REPO / "training" / "configs" / name
        if path.exists():
            load_config(path)


def test_unknown_metadata_category_maps_to_unknown():
    cats = fit_encoder(pd.DataFrame({"mass_shape": ["ROUND", "OVAL"]}), ["mass_shape"])
    encoded = encode(pd.DataFrame({"mass_shape": ["IRREGULAR"]}), cats, ["mass_shape"])
    assert encoded[0, cats["mass_shape"].index("UNKNOWN")] == 1.0
