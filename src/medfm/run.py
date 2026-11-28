"""Benchmark runner.

  medfm --config configs/default.yaml
  medfm --config configs/smoke.yaml        (offline, tiny model, synthetic data)

For every dataset and backbone the runner
  1. extracts frozen features once and caches them,
  2. trains linear probes on 1%, 10% and 100% of the training labels over
     several seeds,
  3. runs BiomedCLIP zero-shot if enabled,
  4. optionally fine-tunes selected backbones end to end,
  5. writes results.csv, significance.csv and figures to the results folder.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import plots
from .data import load_task, stratified_subset
from .finetune import FinetuneConfig, finetune
from .metrics import auroc, evaluate, paired_bootstrap_test
from .models import REGISTRY, build, extract_features
from .probe import linear_probe
from .zeroshot import class_prompts, zero_shot_proba


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _features(cfg, task, backbone_name, extractor, device) -> dict[str, np.ndarray]:
    cache = Path(cfg["cache_dir"]) / f"{task.name}__{backbone_name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    feats = {}
    for split in ("train", "val", "test"):
        images = getattr(task, split).images
        feats[split] = extract_features(extractor, images, batch_size=cfg["batch_size"], progress=cfg.get("progress", True))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **feats)
    return feats


def _row(task, backbone, mode, fraction, seed, n_train, estimates, extra=None) -> dict:
    row = {
        "dataset": task.name,
        "backbone": backbone,
        "medical": REGISTRY[backbone].medical,
        "mode": mode,
        "fraction": fraction,
        "seed": seed,
        "n_train": n_train,
    }
    for name, est in estimates.items():
        row[name] = est.value
        row[f"{name}_low"] = est.low
        row[f"{name}_high"] = est.high
    row.update(extra or {})
    return row


def run(cfg: dict) -> pd.DataFrame:
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = _device(cfg.get("device", "auto"))
    rows: list[dict] = []
    probas: dict[tuple, np.ndarray] = {}  # (dataset, backbone, mode) -> test proba at 100%, seed 0
    labels: dict[str, np.ndarray] = {}
    n_boot = cfg.get("n_boot", 1000)

    for ds_name in cfg["datasets"]:
        task = load_task(ds_name, size=cfg.get("image_size", 224), root=cfg.get("data_dir", "data"))
        y_test = task.test.labels
        labels[ds_name] = y_test
        print(f"\n== {ds_name}: {task.n_classes} classes, "
              f"train/val/test = {len(task.train.labels)}/{len(task.val.labels)}/{len(task.test.labels)}")

        for bb in cfg["backbones"]:
            t0 = time.time()
            extractor = build(bb, device)
            feats = _features(cfg, task, bb, extractor, device)
            print(f"  {bb:18s} features {feats['train'].shape[1]}-d in {time.time() - t0:.0f}s")

            for fraction in cfg["fractions"]:
                seeds = [0] if fraction == 1.0 else cfg["seeds"]
                for seed in seeds:
                    idx = stratified_subset(task.train.labels, fraction, seed)
                    res = linear_probe(feats["train"][idx], task.train.labels[idx], feats["val"], task.val.labels,
                                       feats["test"], task.n_classes)
                    est = evaluate(y_test, res.test_proba, n_boot=n_boot, seed=seed)
                    rows.append(_row(task, bb, "linear_probe", fraction, seed, len(idx), est,
                                     {"C": res.C, "val_auroc": res.val_auroc}))
                    if fraction == 1.0:
                        probas[(ds_name, bb, "linear_probe")] = res.test_proba
                    print(f"    probe {fraction:>5.0%} seed {seed}: AUROC {est['auroc']}")

            if bb == "biomedclip" and cfg.get("zero_shot", True):
                prompts = class_prompts(ds_name, task.class_names)
                proba = zero_shot_proba(feats["test"], extractor.encode_text, prompts)
                est = evaluate(y_test, proba, n_boot=n_boot)
                rows.append(_row(task, bb, "zero_shot", 0.0, 0, 0, est))
                probas[(ds_name, bb, "zero_shot")] = proba
                print(f"    zero-shot:          AUROC {est['auroc']}")

            del extractor
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ft = cfg.get("finetune") or {}
        for bb in ft.get("backbones", []):
            ft_cfg = FinetuneConfig(**{k: v for k, v in ft.items() if k not in ("backbones", "fraction")})
            idx = stratified_subset(task.train.labels, ft.get("fraction", 1.0), ft_cfg.seed)
            t0 = time.time()
            extractor = build(bb, device)
            proba, info = finetune(extractor, task.train.images[idx], task.train.labels[idx],
                                   task.val.images, task.val.labels, task.test.images, task.n_classes, ft_cfg)
            est = evaluate(y_test, proba, n_boot=n_boot)
            rows.append(_row(task, bb, "finetune", ft.get("fraction", 1.0), ft_cfg.seed, len(idx), est,
                             {"val_auroc": info["best_val_auroc"], "epochs": info["epochs_run"]}))
            probas[(ds_name, bb, "finetune")] = proba
            (out / f"finetune_{ds_name}_{bb}.json").write_text(json.dumps(info, indent=2))
            print(f"  finetune {bb}: AUROC {est['auroc']} ({info['epochs_run']} epochs, {time.time() - t0:.0f}s)")
            del extractor
            gc.collect()

        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)  # checkpoint after each dataset

    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    np.savez_compressed(out / "test_probabilities.npz",
                        **{"__".join(k): v for k, v in probas.items()},
                        **{f"labels__{k}": v for k, v in labels.items()})

    sig = significance(probas, labels, cfg.get("baseline", "resnet50_imagenet"), n_boot)
    sig.to_csv(out / "significance.csv", index=False)
    plots.make_all(df, probas, labels, out)
    print(f"\nSaved results to {out.resolve()}")
    return df


def significance(probas, labels, baseline: str, n_boot: int) -> pd.DataFrame:
    """Paired bootstrap AUROC difference of every model against the baseline probe."""
    rows = []
    for (ds, bb, mode), proba in probas.items():
        ref = probas.get((ds, baseline, "linear_probe"))
        if ref is None or (bb == baseline and mode == "linear_probe"):
            continue
        test = paired_bootstrap_test(auroc, labels[ds], proba, ref, n_boot=n_boot)
        rows.append({"dataset": ds, "backbone": bb, "mode": mode, "baseline": baseline, **test})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MedFM-Bench runner")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="*", help="override datasets in the config")
    parser.add_argument("--backbones", nargs="*", help="override backbones in the config")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.datasets:
        cfg["datasets"] = args.datasets
    if args.backbones:
        cfg["backbones"] = args.backbones
    run(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
