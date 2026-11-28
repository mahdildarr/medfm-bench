"""End-to-end fine-tuning baseline.

Linear probing keeps the backbone frozen. Fine-tuning updates it, which
usually helps when labels are plentiful and the target domain is far from the
pretraining data. Running both shows whether a medical model's advantage
survives once a general model is allowed to adapt.

Recipe: AdamW, lower learning rate for the backbone than for the head, cosine
schedule with warm-up, light augmentation, early stopping on validation AUROC.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .metrics import auroc
from .models import FeatureExtractor, extract_features


@dataclass
class FinetuneConfig:
    epochs: int = 10
    batch_size: int = 32
    lr_head: float = 1e-3
    lr_backbone: float = 1e-5
    weight_decay: float = 0.05
    warmup_frac: float = 0.1
    patience: int = 3
    seed: int = 0


class Classifier(nn.Module):
    def __init__(self, extractor: FeatureExtractor, feat_dim: int, n_classes: int) -> None:
        super().__init__()
        self.extractor = extractor
        self.head = nn.Linear(feat_dim, n_classes)
        for p in self.extractor.model.parameters():
            p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extractor.forward_features(x).float())


def _augment(x: torch.Tensor) -> torch.Tensor:
    # horizontal flip and small brightness/contrast jitter; medical images are
    # not flipped vertically because anatomy has a canonical orientation
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    scale = 1 + 0.1 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    shift = 0.1 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5)
    return x * scale + shift


@torch.no_grad()
def _predict(model: Classifier, images: np.ndarray, batch_size: int, device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = model.extractor.to_tensor(images[i : i + batch_size], device)
        out.append(torch.softmax(model(x), dim=-1).cpu().numpy())
    return np.concatenate(out)


def finetune(
    extractor: FeatureExtractor,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    test_images: np.ndarray,
    n_classes: int,
    cfg: FinetuneConfig = FinetuneConfig(),
) -> tuple[np.ndarray, dict]:
    device = next(extractor.model.parameters()).device
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    feat_dim = extract_features(extractor, train_images[:2]).shape[1]
    model = Classifier(extractor, feat_dim, n_classes).to(device)

    counts = np.bincount(train_labels, minlength=n_classes).astype(np.float64)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / n_classes, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    optim = torch.optim.AdamW(
        [
            {"params": model.extractor.model.parameters(), "lr": cfg.lr_backbone},
            {"params": model.head.parameters(), "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_images) / cfg.batch_size)
    total = cfg.epochs * steps_per_epoch
    warmup = max(1, int(cfg.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score, best_state, bad_epochs, history = -1.0, None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(train_images))
        running = 0.0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            x = _augment(model.extractor.to_tensor(train_images[idx], device))
            y = torch.from_numpy(train_labels[idx]).long().to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item() * len(idx)
        val_score = auroc(val_labels, _predict(model, val_images, cfg.batch_size, device))
        history.append({"epoch": epoch + 1, "train_loss": running / len(order), "val_auroc": val_score})
        if val_score > best_score:
            best_score, best_state, bad_epochs = val_score, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    proba = _predict(model, test_images, cfg.batch_size, device)
    return proba, {"best_val_auroc": best_score, "epochs_run": len(history), "history": history}
