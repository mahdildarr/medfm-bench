"""Figures for the benchmark report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import reliability_curve
from .models import REGISTRY

PRETTY = {
    "resnet50_imagenet": "ResNet-50 (ImageNet)",
    "dinov2_vitb14": "DINOv2 ViT-B",
    "biomedclip": "BiomedCLIP",
    "rad_dino": "RAD-DINO",
    "xrv_densenet121": "XRV DenseNet-121",
    "tiny_cnn": "Tiny CNN (random)",
}
DATASET_PRETTY = {
    "pneumoniamnist": "Chest X-ray (pneumonia)",
    "breastmnist": "Breast ultrasound",
    "bloodmnist": "Blood cell microscopy",
    "organamnist": "Abdominal CT (organs)",
    "synthetic": "Synthetic shapes",
}


def _style(backbone: str) -> dict:
    medical = REGISTRY[backbone].medical if backbone in REGISTRY else False
    return {"linestyle": "-" if medical else "--", "marker": "o" if medical else "s"}


def label_efficiency(df: pd.DataFrame, out: Path) -> None:
    probe = df[df["mode"] == "linear_probe"]
    datasets = list(dict.fromkeys(probe["dataset"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = probe[probe["dataset"] == ds]
        for bb, g in sub.groupby("backbone", sort=False):
            stats = g.groupby("fraction")["auroc"].agg(["mean", "std"]).fillna(0).sort_index()
            ax.errorbar(stats.index * 100, stats["mean"], yerr=stats["std"], capsize=3,
                        label=PRETTY.get(bb, bb), **_style(bb))
        zs = df[(df["dataset"] == ds) & (df["mode"] == "zero_shot")]
        if len(zs):
            ax.axhline(zs["auroc"].iloc[0], color="gray", ls=":", label="BiomedCLIP zero-shot")
        ax.set_xscale("log")
        ax.set_xlabel("% of training labels")
        ax.set_title(DATASET_PRETTY.get(ds, ds), fontsize=11)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test AUROC (linear probe)")
    handles, lbls = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=min(6, len(lbls)), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Label efficiency: solid = medical pretraining, dashed = general pretraining")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "label_efficiency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def auroc_heatmap(df: pd.DataFrame, out: Path) -> None:
    full = df[(df["fraction"] == 1.0) | (df["mode"] == "zero_shot")].copy()
    full["model"] = full.apply(lambda r: PRETTY.get(r.backbone, r.backbone)
                               + ("" if r["mode"] == "linear_probe" else f" [{r['mode'].replace('_', '-')}]"), axis=1)
    table = full.pivot_table(index="model", columns="dataset", values="auroc", aggfunc="first")
    table = table[[c for c in DATASET_PRETTY if c in table.columns]]
    fig, ax = plt.subplots(figsize=(1.9 * table.shape[1] + 3, 0.6 * table.shape[0] + 1.8))
    im = ax.imshow(table.values, cmap="viridis", vmin=np.nanmin(table.values) - 0.02, vmax=1.0, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [DATASET_PRETTY.get(c, c) for c in table.columns], rotation=20, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    best = np.nanargmax(table.values, axis=0)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                        color="black" if v > np.nanmean(table.values) else "white",
                        fontweight="bold" if best[j] == i else "normal")
    fig.colorbar(im, ax=ax, label="test AUROC")
    ax.set_title("Test AUROC with 100% of labels (bold = best per dataset)")
    fig.tight_layout()
    fig.savefig(out / "auroc_heatmap.png", dpi=150)
    plt.close(fig)


def reliability(probas: dict, labels: dict, out: Path) -> None:
    keys = [k for k in probas if k[2] == "linear_probe"]
    datasets = list(dict.fromkeys(k[0] for k in keys))
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        ax.plot([0, 1], [0, 1], color="gray", lw=1)
        for (d, bb, _), proba in probas.items():
            if d == ds and _ == "linear_probe":
                conf, acc, _counts = reliability_curve(labels[ds], proba)
                ax.plot(conf, acc, label=PRETTY.get(bb, bb), **_style(bb))
        ax.set_xlabel("confidence")
        ax.set_title(DATASET_PRETTY.get(ds, ds), fontsize=11)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Reliability diagrams (linear probe, 100% labels)")
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)


def make_all(df: pd.DataFrame, probas: dict, labels: dict, out: Path) -> None:
    out = Path(out)
    label_efficiency(df, out)
    auroc_heatmap(df, out)
    reliability(probas, labels, out)
