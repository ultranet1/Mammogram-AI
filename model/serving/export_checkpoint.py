"""Turn a trained checkpoint into a served model version (used by `make export-model`)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd
from PIL import Image

from mammo_model.export import publish
from mammo_model.inference import prepare
from mammo_model.models import load_checkpoint
from mammo_model.testing import make_phantom

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--repository", required=True)
    ap.add_argument("--architecture", default="resnet50_cam2")
    ap.add_argument("--roi-lambda", type=float, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--crop-pad-frac", type=float, default=0.02)
    ap.add_argument("--metrics-from", help="results folder with classification_test.csv and localisation_test.csv")
    args = ap.parse_args()

    metrics = {}
    if args.metrics_from:
        folder = Path(args.metrics_from)
        cls = pd.read_csv(folder / "classification_test.csv").set_index("model").loc["selected"]
        loc = pd.read_csv(folder / "localisation_test.csv").query("model == 'selected' and subset == 'all'").iloc[0]
        metrics = {k: float(cls[k]) for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "balanced_acc", "f1")}
        metrics.update({f"loc_{k}": float(loc[k]) for k in ("pointing_game", "pixel_auc", "pixel_ap", "dice@0.5")})

    parity = []
    for seed in range(20):   # synthetic inputs; the notebook uses locked-test images instead
        buf = io.BytesIO()
        Image.fromarray(make_phantom(seed=seed, lesion=(0.25 + 0.02 * seed, 0.3 + 0.02 * seed, 0.06))).save(buf, format="PNG")
        parity.append(prepare(buf.getvalue(), args.image_size, args.crop_pad_frac).tensor)

    model = load_checkpoint(args.checkpoint, args.architecture)
    version, folder = publish(
        args.repository, model, architecture=args.architecture, roi_lambda=args.roi_lambda, threshold=args.threshold,
        image_size=args.image_size, crop_pad_frac=args.crop_pad_frac, parity_inputs=parity,
        checkpoint=args.checkpoint, metrics=metrics, experiment="exported from checkpoint")
    print(f"Published {folder} (version {version})")


if __name__ == "__main__":
    main()
