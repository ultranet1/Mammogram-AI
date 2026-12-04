"""PyTorch datasets over the preprocessing cache (one class per dataset)."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from mammo_model.data.cache import CacheLayout
from mammo_model.preprocessing import to_model_input


def augment_pair(img: Image.Image, mask: Image.Image):
    """Flip, small rotation/shift, brightness and contrast; geometry applied to both."""
    if random.random() < 0.5:
        img, mask = TF.hflip(img), TF.hflip(mask)
    if random.random() < 0.8:
        angle = random.uniform(-8, 8)
        dx, dy = int(0.03 * img.size[0]), int(0.03 * img.size[1])
        shift = (random.randint(-dx, dx), random.randint(-dy, dy))
        img = TF.affine(img, angle=angle, translate=shift, scale=1.0, shear=[0.0, 0.0],
                        interpolation=InterpolationMode.BILINEAR, fill=0)
        mask = TF.affine(mask, angle=angle, translate=shift, scale=1.0, shear=[0.0, 0.0],
                         interpolation=InterpolationMode.NEAREST, fill=0)
    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.15))
    return img, mask


class CBISDDSMDataset(Dataset):
    """Cached image, its true-class ROI mask, label and IDs."""

    def __init__(self, df: pd.DataFrame, layout: CacheLayout, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.layout = layout
        self.train = train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        img = Image.open(self.layout.image(r.sample_id)).convert("L")
        mask = Image.open(self.layout.true_class_mask(r.sample_id, r.label)).convert("L")
        if self.train:
            img, mask = augment_pair(img, mask)
        image = torch.from_numpy(to_model_input(np.asarray(img, dtype=np.uint8)))
        mask_t = torch.from_numpy((np.asarray(mask, np.float32) > 127).astype(np.float32)).unsqueeze(0)
        return {
            "image": image.float(),
            "label": torch.tensor(int(r.label)),
            "mask": mask_t,
            "has_mask": torch.tensor(float(r.has_trueclass_mask)),
            "sample_id": r.sample_id,
            "patient_id": str(r.patient_id),
        }
