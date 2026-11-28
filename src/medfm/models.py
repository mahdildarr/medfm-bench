"""Backbone registry.

Every backbone is wrapped as a frozen feature extractor that takes a batch of
uint8 images (n, H, W) or (n, H, W, 3) and returns (n, d) float features. Each
wrapper applies the preprocessing its model was trained with, because feeding
a model the wrong normalisation is one of the easiest ways to make a strong
model look weak in a benchmark.

  resnet50_imagenet  supervised ImageNet-1k (torchvision V2 weights)
  dinov2_vitb14      self-supervised on LVD-142M natural images (Meta)
  biomedclip         CLIP trained on 15M PubMed figure-caption pairs (Microsoft)
  rad_dino           DINOv2 continued on chest X-rays (Microsoft)
  xrv_densenet121    supervised on 8 public chest X-ray datasets (TorchXRayVision)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class BackboneInfo:
    name: str
    family: str
    pretraining: str
    medical: bool
    build: Callable[[], "FeatureExtractor"] = field(repr=False)


class FeatureExtractor(nn.Module):
    """Base class: converts uint8 arrays to the model's input and returns features."""

    input_size = 224
    mean = IMAGENET_MEAN
    std = IMAGENET_STD
    grayscale = False  # True: model expects one channel

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def to_tensor(self, images: np.ndarray, device) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(images)).to(device)
        if x.ndim == 3:  # (n, H, W) grayscale
            x = x.unsqueeze(-1)
        x = x.permute(0, 3, 1, 2).float() / 255.0  # (n, C, H, W) in [0, 1]
        if self.grayscale and x.shape[1] == 3:
            x = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        elif not self.grayscale and x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.mean[: x.shape[1]], device=device).view(1, -1, 1, 1)
        std = torch.tensor(self.std[: x.shape[1]], device=device).view(1, -1, 1, 1)
        return (x - mean) / std

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @torch.no_grad()
    def forward(self, images: np.ndarray) -> torch.Tensor:
        device = next(self.model.parameters()).device
        return self.forward_features(self.to_tensor(images, device)).float()


class ResNet50(FeatureExtractor):
    def __init__(self) -> None:
        import torchvision

        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Identity()
        super().__init__(model)


class DINOv2(FeatureExtractor):
    def __init__(self, variant: str = "vit_base_patch14_dinov2.lvd142m") -> None:
        import timm

        model = timm.create_model(variant, pretrained=True, num_classes=0, img_size=224)
        super().__init__(model)


class BiomedCLIP(FeatureExtractor):
    """Image tower of BiomedCLIP. Also exposes the text tower for zero-shot use."""

    hub_id = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    mean = CLIP_MEAN
    std = CLIP_STD

    def __init__(self) -> None:
        import open_clip

        clip, _ = open_clip.create_model_from_pretrained(self.hub_id)
        super().__init__(clip)
        self.tokenizer = open_clip.get_tokenizer(self.hub_id)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(x)

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        device = next(self.model.parameters()).device
        tokens = self.tokenizer(prompts, context_length=256).to(device)
        return self.model.encode_text(tokens).float()


class RadDINO(FeatureExtractor):
    hub_id = "microsoft/rad-dino"
    input_size = 518
    mean = (0.5307, 0.5307, 0.5307)
    std = (0.2583, 0.2583, 0.2583)

    def __init__(self) -> None:
        from transformers import AutoModel

        super().__init__(AutoModel.from_pretrained(self.hub_id))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).pooler_output


class XRVDenseNet(FeatureExtractor):
    """TorchXRayVision expects one channel scaled to [-1024, 1024]."""

    grayscale = True

    def __init__(self) -> None:
        import torchxrayvision as xrv

        super().__init__(xrv.models.DenseNet(weights="densenet121-res224-all"))

    def to_tensor(self, images: np.ndarray, device) -> torch.Tensor:
        self.mean, self.std = (0.5,), (0.5 / 1024.0,)  # maps [0, 1] -> [-1024, 1024]
        return super().to_tensor(images, device)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.features2(x)


class TinyCNN(FeatureExtractor):
    """Randomly initialised network for tests and smoke runs (no download)."""

    input_size = 64

    def __init__(self, dim: int = 32, seed: int = 0) -> None:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, dim, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        super().__init__(model)


REGISTRY: dict[str, BackboneInfo] = {
    info.name: info
    for info in [
        BackboneInfo("resnet50_imagenet", "CNN", "ImageNet-1k, supervised", False, ResNet50),
        BackboneInfo("dinov2_vitb14", "ViT-B/14", "LVD-142M natural images, self-supervised", False, DINOv2),
        BackboneInfo("biomedclip", "ViT-B/16", "PMC-15M figure-caption pairs, contrastive", True, BiomedCLIP),
        BackboneInfo("rad_dino", "ViT-B/14", "Chest X-rays, self-supervised (DINOv2)", True, RadDINO),
        BackboneInfo("xrv_densenet121", "CNN", "8 chest X-ray datasets, supervised", True, XRVDenseNet),
        BackboneInfo("tiny_cnn", "CNN", "random init (smoke test)", False, TinyCNN),
    ]
}


def build(name: str, device: str | torch.device = "cpu") -> FeatureExtractor:
    if name not in REGISTRY:
        raise KeyError(f"Unknown backbone '{name}'. Available: {', '.join(REGISTRY)}")
    return REGISTRY[name].build().to(device)


@torch.no_grad()
def extract_features(extractor: FeatureExtractor, images: np.ndarray, batch_size: int = 64, progress: bool = False) -> np.ndarray:
    if extractor.input_size > 300:  # high-resolution models (RAD-DINO at 518 px) need smaller batches
        batch_size = max(8, batch_size // 4)
    batches = range(0, len(images), batch_size)
    if progress:
        from tqdm.auto import tqdm

        batches = tqdm(batches, leave=False)
    out = [extractor(images[i : i + batch_size]).cpu().numpy() for i in batches]
    return np.concatenate(out).astype(np.float32)
