"""Two-stage training with ROI attention loss."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from mammo_model.config import ModelConfig, TrainConfig
from mammo_model.losses import attention_loss
from mammo_model.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(dataset: Dataset, batch_size: int, *, shuffle: bool, seed: int = 42, num_workers: int = 0) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=generator,
    )


def freeze_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False


def set_trainable(model: nn.Module, stage: str, finetune_prefixes: list[str]) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("cam_conv") or (
            stage == "finetune" and any(name.startswith(prefix) for prefix in finetune_prefixes)
        )


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        prob = torch.softmax(model(batch["image"].to(device)).float(), 1)[:, 1].cpu().numpy()
        for sid, pid, y, p in zip(batch["sample_id"], batch["patient_id"], batch["label"].numpy(), prob):
            rows.append({"sample_id": sid, "patient_id": pid, "y_true": int(y), "p_malignant": float(p)})
    return pd.DataFrame(rows)


@dataclass
class TrainResult:
    lam: float
    model: nn.Module
    best_val_auc: float
    history: pd.DataFrame
    state_dict: dict = field(repr=False, default_factory=dict)


class Trainer:
    """Train one model per lambda with identical data order (fresh seed each time)."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        train_ds: Dataset,
        val_ds: Dataset,
        device: torch.device,
        log_metrics: Callable[[dict], None] | None = None,
    ):
        self.model_cfg = model_cfg
        self.cfg = train_cfg
        self.train_ds = train_ds
        self.val_loader = make_loader(val_ds, train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)
        self.device = device
        self.log_metrics = log_metrics or (lambda _row: None)
        self.ce = nn.CrossEntropyLoss()

    def _val_auc(self, model: nn.Module) -> float:
        vp = predict_probabilities(model, self.val_loader, self.device)
        if vp.y_true.nunique() < 2:
            return float("nan")
        return float(roc_auc_score(vp.y_true, vp.p_malignant))

    def _run_stage(self, model, lam, epochs, opt, sched, start_epoch, loader):
        cfg, device = self.cfg, self.device
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_state, patience, history = -np.inf, None, cfg.patience, []
        for epoch in range(1, epochs + 1):
            model.train()
            freeze_bn(model)
            cls_sum = att_sum = 0.0
            n = n_sup = 0
            for batch in tqdm(loader, leave=False, desc=f"λ={lam} ep{start_epoch + epoch}"):
                x, y = batch["image"].to(device), batch["label"].to(device)
                mask, has_mask = batch["mask"].to(device), batch["has_mask"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits, cam = model(x, return_cam=True)
                    loss_cls = self.ce(logits, y)
                    loss_att = (attention_loss(cam, mask, y, has_mask, cfg.supervision_size)
                                if lam > 0 else cam.new_tensor(0.0))
                    loss = loss_cls + lam * loss_att
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                bs, sup = x.size(0), int(has_mask.sum().item())
                cls_sum += loss_cls.item() * bs
                n += bs
                if sup > 0:
                    att_sum += loss_att.detach().item() * sup
                    n_sup += sup
            auc = self._val_auc(model)
            if sched is not None and np.isfinite(auc):
                sched.step(auc)
            row = {"lambda": lam, "epoch": start_epoch + epoch, "cls_loss": cls_sum / max(n, 1),
                   "att_loss": att_sum / max(n_sup, 1), "n_supervised": n_sup, "val_auc": auc}
            history.append(row)
            self.log_metrics(row)
            score = auc if np.isfinite(auc) else -np.inf
            if score > best or best_state is None:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = cfg.patience
            else:
                patience -= 1
                if patience <= 0:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return history, best, best_state

    def train_lambda(self, lam: float) -> TrainResult:
        cfg = self.cfg
        seed_everything(cfg.seed)
        loader = make_loader(self.train_ds, cfg.batch_size, shuffle=True, seed=cfg.seed, num_workers=cfg.num_workers)
        model = build_model(self.model_cfg.architecture, pretrained=self.model_cfg.pretrained).to(self.device)
        history: list[dict] = []
        best, best_state = -np.inf, None

        set_trainable(model, "head", self.model_cfg.finetune_prefixes)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.head_lr, weight_decay=cfg.weight_decay)
        h, b, s = self._run_stage(model, lam, cfg.head_epochs, opt, None, 0, loader)
        history += h
        if b > best or best_state is None:
            best, best_state = b, s

        set_trainable(model, "finetune", self.model_cfg.finetune_prefixes)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.finetune_lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
        h, b, s = self._run_stage(model, lam, cfg.finetune_epochs, opt, sched, len(history), loader)
        history += h
        if b > best:
            best, best_state = b, s

        model.load_state_dict(best_state)
        model.eval()
        return TrainResult(lam, model, float(best), pd.DataFrame(history), best_state)
