import numpy as np
import pandas as pd
import torch

from medfm.models import REGISTRY, FeatureExtractor, TinyCNN, XRVDenseNet, extract_features


class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


def test_registry_marks_medical_models():
    assert {n for n, i in REGISTRY.items() if i.medical} == {"biomedclip", "rad_dino", "xrv_densenet121"}


def test_grayscale_input_is_expanded_and_normalised():
    fx = FeatureExtractor(Identity())
    imgs = np.full((2, 100, 100), 255, dtype=np.uint8)
    x = fx.to_tensor(imgs, "cpu")
    assert x.shape == (2, 3, 224, 224)
    expected = (1 - 0.485) / 0.229
    assert torch.allclose(x[:, 0], torch.full_like(x[:, 0], expected), atol=1e-5)


def test_rgb_to_single_channel_for_xray_models():
    fx = XRVDenseNet.__new__(XRVDenseNet)
    FeatureExtractor.__init__(fx, Identity())
    imgs = np.zeros((1, 224, 224, 3), dtype=np.uint8)
    imgs[..., :] = 255
    x = fx.to_tensor(imgs, "cpu")
    assert x.shape == (1, 1, 224, 224)
    assert torch.allclose(x, torch.full_like(x, 1024.0), atol=1e-2)  # white -> +1024
    imgs[..., :] = 0
    assert torch.allclose(fx.to_tensor(imgs, "cpu"), torch.full((1, 1, 224, 224), -1024.0), atol=1e-2)


def test_backbone_is_frozen_and_features_batch_correctly():
    fx = TinyCNN(dim=8)
    assert all(not p.requires_grad for p in fx.model.parameters())
    imgs = np.random.default_rng(0).integers(0, 255, (70, 64, 64), dtype=np.uint8)
    a = extract_features(fx, imgs, batch_size=16)
    b = extract_features(fx, imgs, batch_size=70)
    assert a.shape == (70, 8)
    assert np.allclose(a, b, atol=1e-5)


def test_smoke_benchmark_end_to_end(tmp_path):
    from medfm.run import run
    cfg = {
        "datasets": ["synthetic"], "backbones": ["tiny_cnn"], "baseline": "tiny_cnn",
        "image_size": 64, "fractions": [0.1, 1.0], "seeds": [0, 1], "n_boot": 50,
        "zero_shot": False, "batch_size": 64, "device": "cpu", "progress": False,
        "finetune": {"backbones": ["tiny_cnn"], "epochs": 1, "batch_size": 32},
        "cache_dir": str(tmp_path / "cache"), "results_dir": str(tmp_path / "results"),
    }
    df = run(cfg)
    assert set(df["mode"]) == {"linear_probe", "finetune"}
    assert len(df[df["mode"] == "linear_probe"]) == 3  # 2 seeds at 10% + 1 at 100%
    out = tmp_path / "results"
    for f in ["results.csv", "significance.csv", "label_efficiency.png", "auroc_heatmap.png", "reliability.png"]:
        assert (out / f).exists(), f
    sig = pd.read_csv(out / "significance.csv")
    assert list(sig["mode"]) == ["finetune"]
    # cached features are reused on a second run
    assert (tmp_path / "cache" / "synthetic__tiny_cnn.npz").exists()
