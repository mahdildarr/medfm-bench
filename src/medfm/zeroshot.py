"""Zero-shot classification with BiomedCLIP.

No training labels are used: each class is described by a few text prompts,
and an image is assigned to the class whose averaged prompt embedding is most
similar to the image embedding (Radford et al., 2021).
"""

from __future__ import annotations

import numpy as np
import torch

# Prompt templates per dataset. {} is replaced by a cleaned class name.
TEMPLATES = {
    "pneumoniamnist": ["a chest X-ray showing {}.", "chest radiograph, {}.", "a frontal chest X-ray of a child with {}."],
    "breastmnist": ["a breast ultrasound image showing {}.", "breast ultrasound, {}.", "an ultrasound of a {} breast lesion."],
    "bloodmnist": ["a microscopy image of a {}.", "a blood smear showing a {}.", "a peripheral blood cell: {}."],
    "organamnist": ["an abdominal CT slice of the {}.", "axial CT image showing the {}.", "a CT scan of the {}."],
}
DEFAULT_TEMPLATES = ["a medical image of {}.", "an image showing {}."]

# MedMNIST label strings are terse; these make them read like captions.
CLASS_ALIASES = {
    "pneumoniamnist": {"normal": "normal lungs", "pneumonia": "pneumonia"},
    "breastmnist": {"malignant": "malignant", "normal, benign": "benign"},
}


def class_prompts(dataset: str, class_names: list[str]) -> list[list[str]]:
    aliases = CLASS_ALIASES.get(dataset, {})
    templates = TEMPLATES.get(dataset, DEFAULT_TEMPLATES)
    prompts = []
    for name in class_names:
        clean = aliases.get(name, name.replace("_", " ").replace("-", " ").lower())
        prompts.append([t.format(clean) for t in templates])
    return prompts


def zero_shot_proba(image_features: np.ndarray, text_encoder, prompts: list[list[str]], logit_scale: float = 100.0) -> np.ndarray:
    """text_encoder: callable list[str] -> (m, d) tensor."""
    class_embs = []
    for class_prompts_ in prompts:
        e = text_encoder(class_prompts_)
        e = e / e.norm(dim=-1, keepdim=True)
        mean = e.mean(dim=0)
        class_embs.append(mean / mean.norm())
    text = torch.stack(class_embs).cpu()
    img = torch.from_numpy(image_features).float()
    img = img / img.norm(dim=-1, keepdim=True)
    logits = logit_scale * img @ text.T
    return torch.softmax(logits, dim=-1).numpy()
