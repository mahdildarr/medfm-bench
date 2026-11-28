# MedFM-Bench

**Do medical foundation models actually beat general-purpose vision backbones?**

Foundation models pretrained on medical data (BiomedCLIP, RAD-DINO, TorchXRayVision) are often assumed to be the better starting point for medical imaging. This project tests that assumption under one controlled protocol: the same datasets, the same splits, the same classifier, the same metrics, with confidence intervals and significance tests instead of single numbers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahdildarr/medfm-bench/blob/main/notebooks/MedFM_Bench_Colab.ipynb)

## Research questions

1. **Representation quality.** With a frozen backbone and a linear classifier, which pretraining gives the most useful features for each imaging modality?
2. **Label efficiency.** Does medical pretraining matter more when only 1% or 10% of the labels are available?
3. **Domain specificity.** Do chest X-ray models (RAD-DINO, TorchXRayVision) transfer to ultrasound, microscopy and CT, or does their advantage stay inside radiography?
4. **Zero-shot.** How far can BiomedCLIP go with text prompts and no training labels at all?
5. **Fine-tuning.** Does the gap between a general and a medical model survive once both are fine-tuned end to end?
6. **Calibration.** Are the predicted probabilities trustworthy (ECE, reliability diagrams)?

## Models

| Backbone | Architecture | Pretraining data | Medical |
|---|---|---|---|
| ResNet-50 | CNN | ImageNet-1k, supervised (torchvision V2 weights) | no |
| DINOv2 | ViT-B/14 | LVD-142M natural images, self-supervised | no |
| BiomedCLIP | ViT-B/16 + PubMedBERT | PMC-15M figure-caption pairs, contrastive | yes |
| RAD-DINO | ViT-B/14 | Chest X-rays, self-supervised (DINOv2 recipe) | yes |
| TorchXRayVision DenseNet-121 | CNN | 8 public chest X-ray datasets, supervised | yes |

Each model receives the preprocessing it was trained with: ImageNet statistics for ResNet-50 and DINOv2, CLIP statistics for BiomedCLIP, 518 px input and its own statistics for RAD-DINO, and single-channel input scaled to [-1024, 1024] for TorchXRayVision. Getting this wrong silently penalises a model, so it is covered by unit tests.

## Datasets

MedMNIST+ at 224 x 224, official train/val/test splits:

| Dataset | Modality | Task | Classes | Train / Val / Test |
|---|---|---|---|---|
| PneumoniaMNIST | Pediatric chest X-ray | normal vs pneumonia | 2 | 4,708 / 524 / 624 |
| BreastMNIST | Breast ultrasound | benign/normal vs malignant | 2 | 546 / 78 / 156 |
| BloodMNIST | Blood cell microscopy | cell type | 8 | 11,959 / 1,712 / 3,421 |
| OrganAMNIST | Abdominal CT (axial) | organ | 11 | 34,561 / 6,491 / 17,778 |

The four modalities sit at different distances from both natural images and chest X-rays, which is what makes question 3 answerable.

## Protocol

```mermaid
flowchart LR
    D[MedMNIST+ 224px] --> B[Frozen backbone<br/>model-specific preprocessing]
    B --> F[(Feature cache)]
    F --> P[Linear probe<br/>logistic regression, C tuned on val]
    P --> S1[1% / 10% / 100% labels<br/>3 seeds for subsets]
    B --> Z[BiomedCLIP zero-shot<br/>prompt ensembles]
    D --> FT[End-to-end fine-tuning<br/>ResNet-50 vs BiomedCLIP]
    S1 --> M[AUROC, balanced acc, ECE<br/>bootstrap 95% CI]
    Z --> M
    FT --> M
    M --> T[Paired bootstrap test<br/>vs ResNet-50 baseline]
```

- **Linear probe.** Features are standardised; an L2-regularised logistic regression with balanced class weights is trained, and C is selected from {1e-4, ..., 10} by validation AUROC. The test set is used once.
- **Label efficiency.** Class-stratified subsets of 1% and 10% of the training set (at least two examples per class), repeated over three seeds. Validation and test sets are never subsampled.
- **Zero-shot.** Each class is described by three modality-specific prompt templates; the averaged text embedding acts as the classifier.
- **Fine-tuning.** AdamW with a 100x lower learning rate for the backbone than the head, cosine schedule with warm-up, horizontal flip and intensity jitter, early stopping on validation AUROC.
- **Statistics.** 95% percentile bootstrap intervals over test samples (1,000 resamples). Model comparisons use a paired bootstrap on the same resampled indices, so the correlation between two models evaluated on the same images is respected.

## Results

<!-- Run the Colab notebook, copy the figures to docs/results/ and fill in this section. -->

Results will be added after the full benchmark run.

Figures produced by the run:

- `auroc_heatmap.png`: test AUROC of every model on every dataset with 100% of labels
- `label_efficiency.png`: AUROC as the label budget shrinks from 100% to 1%
- `reliability.png`: calibration of each model's probabilities
- `significance.csv`: AUROC difference against ResNet-50 with 95% interval and p-value

## Running it

### Colab (recommended)

Open the notebook with the badge above, select a T4 GPU and run all cells. Features and results are stored on Google Drive after every dataset. The full run takes roughly 1.5 to 2.5 hours; `QUICK = True` runs the two small datasets in about 15 minutes.

### Locally

```bash
git clone https://github.com/mahdildarr/medfm-bench.git
cd medfm-bench
pip install -e ".[models,dev]"

pytest                                            # unit tests, offline
python -m medfm.run --config configs/smoke.yaml   # synthetic data, seconds on CPU
python -m medfm.run --config configs/default.yaml # full benchmark, GPU recommended

# subsets
python -m medfm.run --datasets breastmnist --backbones resnet50_imagenet biomedclip
```

## Project structure

```
src/medfm/
  models.py     backbone registry and model-specific preprocessing
  data.py       MedMNIST+ loading and stratified label subsets
  probe.py      linear probe with validation-tuned regularisation
  zeroshot.py   BiomedCLIP prompt-ensemble zero-shot classifier
  finetune.py   end-to-end fine-tuning baseline
  metrics.py    AUROC, balanced accuracy, ECE, bootstrap CI, paired test
  plots.py      figures
  run.py        experiment runner
configs/        full benchmark and offline smoke test
notebooks/      Colab notebook
tests/          unit and end-to-end tests
```

## Limitations

- MedMNIST+ images are downsampled and centre-cropped. Results describe this benchmark, not full-resolution clinical images.
- PneumoniaMNIST and BreastMNIST have small test sets (624 and 156 images), so their confidence intervals are wide. Differences inside overlapping intervals should not be over-read; the paired test is the reference.
- OrganAMNIST slices come from the same patients across neighbouring slices, but MedMNIST splits are patient-level, so there is no leakage between splits.
- Fine-tuning is run for two backbones only, with one hyperparameter setting, to keep the benchmark within a single Colab session.
- Zero-shot accuracy depends on prompt wording. The templates are fixed in `zeroshot.py` and were not tuned on the test set.

## References

- Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.
- Zhang, S. et al. *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs.* arXiv:2303.00915, 2023.
- Pérez-García, F. et al. *Exploring scalable medical image encoders beyond text supervision (RAD-DINO).* Nature Machine Intelligence, 2025.
- Cohen, J. P. et al. *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL, 2022.
- Oquab, M. et al. *DINOv2: Learning robust visual features without supervision.* TMLR, 2024.
- He, K. et al. *Deep residual learning for image recognition.* CVPR, 2016.
- Guo, C. et al. *On calibration of modern neural networks.* ICML, 2017.

## License

MIT. Pretrained weights and datasets keep their own licenses; see each model card and the MedMNIST terms.
