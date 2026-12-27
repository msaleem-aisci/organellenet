# OrganelleNet

**3D Multi-Organelle Segmentation in Volume Electron Microscopy**  
*Accepted at the [NewInML 2026 @ NeurIPS](https://newinml.github.io/NewInML2026NeurIPS/): "Foreground-Seeded Patch Sampling for 3D Multi-Organelle Segmentation in Volume EM"*

OrganelleNet is a modular 3D volumetric segmentation pipeline built for the [CellMap Segmentation Challenge](https://github.com/janelia-cellmap/cellmap-segmentation-challenge) across 22 FIB-SEM datasets. It addresses severe class imbalance, sparse annotations, thin membranes, and visual ambiguity in 3D biological volumes through foreground-seeded patch extraction with bounded spatial jitter, a Dual Field-of-View (Dual-FOV) 3D U-Net with an auxiliary context head, crop-level data splits, and sliding-window evaluation.

---

## Key Highlights and Current Results

* **29 Atomic Organelle Classes** (plus background `ecs` and `cyto`, with unannotated voxels masked via `ignore_index = -1`).
* **Leak-Free Evaluation:** Strict crop-level train/val/test splits evaluated with a 3D sliding window (`64³`).
* **Experiment 1 Baseline (Dual-FOV + Auxiliary Head + Masked Dice-CE):**
  * **Epoch 80 Trained - Test Mean Dice:** **`0.4568`** (Mean IoU: **`0.3312`**) (matching the `0.45` best mean Dice reported in the MISO paper).
* **Experiment 2 (In Progress):** Fresh training run using **`BoundaryWeightedCE_Tversky`** loss (`boundary_weight=2.5`, Tversky `alpha=0.55, beta=0.45`), **`CosineAnnealingLR`** (`1e-4` → `1e-6`) from Epoch 1 and softened adaptive sampling (`gamma=0.7, eps=0.15`).

---

## Architecture: Dual-FOV 3D U-Net + Auxiliary Head

To capture both fine 1–2 voxel membrane boundaries and broader subcellular context:

1. **Local High-Resolution Branch (`64³`):** Processes full resolution EM crops to preserve thin membranes and local organelle textures.
2. **Context Branch (`128³ → 64³`):** Downsamples a wider surrounding EM volume by `2×` to give global spatial awareness.
3. **Auxiliary Context Head (`aux_weight = 0.3`):** Supervises the context branch directly on the coarse `128³` label layout during training to strengthen feature representations.

---

## Sampling Strategy (`HybridDualFOVDataset: Offline ancfore + Dyanamic patch allocation`)

Because organelle annotations are sparse and severely imbalanced, training uses a two level **foreground seeded patch sampling** strategy:

* **50% Class-Balanced Anchor Sampling (`anchor_prob = 0.5`):** Picks one of the 29 active classes using adaptive probabilities, samples a precomputed centroid from `train_anchors.json`, and applies random spatial jitter (`±16` voxels).
* **50% Random Foreground Sampling:** Randomly samples coordinates inside training crops, retrying up to 3 times to ensure at least one foreground organelle voxel is present.
* **Adaptive Class Reweighting (`update_class_probs`):** After each validation epoch, class sampling weights are updated using:
  $$\text{weight}_c = (1 - \text{Dice}_c)^\gamma + \epsilon$$
  * Experiment 1 (Epochs 1–60): `gamma = 1.5, eps = 0.05`
  * Experiment 1 Fine-Tune (Epochs 61–80) & Experiment 2: `gamma = 0.7, eps = 0.15` (prevents extreme oversampling and curbs false-positive bleeding into background).

---

## Label Mapping (29 Atomic Organelles)

Unannotated voxels are mapped to `-1` and ignored in all losses and metrics. Background semantics (`ecs` and `cyto`) are explicitly mapped to `0`.

| Channel | Semantic ID | Name | Channel | Semantic ID | Name |
| :---: | :---: | :--- | :---: | :---: | :--- |
| 0 | 1, 35 | `bg (ecs/cyto)` | 15 | 16 | `er_mem` |
| 1 | 2 | `pm` | 16 | 17 | `er_lum` |
| 2 | 3 | `mito_mem` | 17 | 18 | `eres_mem` |
| 3 | 4 | `mito_lum` | 18 | 19 | `eres_lum` |
| 4 | 5 | `mito_ribo` | 19 | 20 | `ne_mem` |
| 5 | 6 | `golgi_mem` | 20 | 21 | `ne_lum` |
| 6 | 7 | `golgi_lum` | 21 | 22 | `np_out` |
| 7 | 8 | `ves_mem` | 22 | 23 | `np_in` |
| 8 | 9 | `ves_lum` | 23 | 24 | `hchrom` |
| 9 | 10 | `endo_mem` | 24 | 26 | `echrom` |
| 10 | 11 | `endo_lum` | 25 | 28 | `nucpl` |
| 11 | 12 | `lyso_mem` | 26 | 30 | `mt_out` |
| 12 | 13 | `lyso_lum` | 27 | 36 | `mt_in` |
| 13 | 14 | `ld_mem` | 28 | 47 | `perox_mem` |
| 14 | 15 | `ld_lum` | 29 | 48 | `perox_lum` |

---

## Error Analysis: The 4 Core Bottlenecks

Sorting Epoch 80 per-class performance by ground-truth voxel count shows that **voxel count alone is not the primary bottleneck** (e.g., `perox_lum` with `2.4M` voxels achieves `0.855` Dice, whereas `endo_lum` with `41.8M` voxels scores `0.161` Dice). Four structural issues drive the remaining errors:

1. **Class Imbalance:** Extreme voxel-count disparity across the 29 organelle classes.
2. **Structural Complexity:** Curved, tubular, and twisted geometries (e.g., `er_mem`, `golgi_mem`, `mt_out`).
3. **Similar Classes:** Visual ambiguity between neighboring or related classes (e.g., `endo` vs. `lyso`/`ves`/`er`, and `echrom` vs. `hchrom`/`nucpl`).
4. **Thin Membranes:** 1–2 voxel shells tightly wrapping lumens create large membrane-vs-lumen Dice gaps (`ld_lum` `0.758` vs. `ld_mem` `0.283`; `perox_lum` `0.855` vs. `perox_mem` `0.422`; `golgi_lum` `0.600` vs. `golgi_mem` `0.288`).

---

## Loss Functions

### Experiment 1: `MaskedDiceCELoss`
Combines standard `CrossEntropyLoss(weight=manual_weights, ignore_index=-1)` with present-class multi-class Dice loss over foreground channels `1..29`.

### Experiment 2: `BoundaryWeightedCE_Tversky`
A modular loss wrapper designed to handle `ignore_index = -1` safely while targeting thin boundaries and false positives:

* **`BoundaryWeightedCE`:** Uses a fast GPU 3D morphological edge mask (`max_pool3d` dilation ≠ erosion) to apply `boundary_weight = 2.5` strictly on class-transition boundaries.
* **`MaskedTverskyLoss`:** Wraps MONAI's `TverskyLoss` on masked, one-hot foreground channels `1..29` with `alpha = 0.55` (FP penalty) and `beta = 0.45` (FN penalty).

$$L_{\text{total}} = L_{\text{BoundaryWeightedCE}} + L_{\text{Tversky}}$$

---

## Experiment Comparison

| Experiment | Classes | Model | Loss | LR Schedule | Sampler (`gamma`, `eps`) | Test Mean Dice | Test Mean IoU |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| Exp 1 (Ep 30) | 29 | Dual-FOV + Aux | `MaskedDiceCELoss` | Flat `1e-4` | `(1.5, 0.05)` | `0.3474` | `0.2349` |
| Exp 1 (Ep 60) | 29 | Dual-FOV + Aux | `MaskedDiceCELoss` | Flat `1e-4` | `(1.5, 0.05)` | `0.4251` | `0.3046` |
| Exp 1 (Ep 80, FT) | 29 | Dual-FOV + Aux | `MaskedDiceCELoss` | Cosine `3e-5 → 5e-6` | `(0.7, 0.15)` | **`0.4568`** | **`0.3312`** |
| Exp 2 (Running) | 29 | Dual-FOV + Aux | `BoundaryWeightedCE_Tversky` | Cosine `1e-4 → 1e-6` | `(0.7, 0.15)` | *TBD* | *TBD* |

---

## Project Structure

```text
organellenet/
├── configs/                     # YAML experiment configs
│   ├── base.yaml                #   Shared defaults
│   ├── static_unet.yaml         #   13-class, no jitter
│   ├── dynamic_unet.yaml        #   13-class, jitter=32
│   └── latest_unet.yaml         #   14-class, jitter=48, Dice-based
├── code/
│   ├── data/                    # Data loading pipeline
│   │   ├── dataset.py           #   PatchDataset / HybridDualFOVDataset (zarr → tensors)
│   │   ├── sampler.py           #   Balanced foreground-seeded class sampling
│   │   ├── splits.py            #   Crop-level train/val/test split generation
│   │   └── zarr_utils.py        #   Zarr I/O, metadata, extraction
│   ├── models/
│   │   └── unet.py              #   Model factory (MONAI UNet / Dual-FOV UNet)
│   ├── training/
│   │   ├── trainer.py           #   Training loop (AMP, grad accum, early stopping, resume)
│   │   └── losses.py            #   MaskedDiceCELoss, BoundaryWeightedCE, MaskedTverskyLoss
│   ├── evaluation/
│   │   ├── evaluator.py         #   Per-class metrics (Dice, IoU, Precision, Recall, HD95)
│   │   └── visualize.py         #   Training curves, confusion matrices, inference plots
│   ├── utils/
│   │   ├── config.py            #   YAML config loader with inheritance
│   │   └── paths.py             #   Run directory management
│   ├── train.py                 #   Training entry point
│   ├── evaluate.py              #   Evaluation entry point
│   └── infer.py                 #   Sliding window inference entry point
├── patch_sampling/
│   └── improved.py              # Patch & anchor extraction from raw zarr volumes
├── legacy/                      # Original monolithic scripts (preserved)
├── runs/                        # Auto-created experiment output directories
├── commands.md                  # GPU server deployment guide
├── changelog.md                 # Detailed change log
├── requirements.txt             # Python dependencies
└── plan.md                      # Research plan and instructions


<!-- # OrganelleNet

**3D Multi-Organelle Segmentation in Volume Electron Microscopy**  
*Accepted at the [NewInML 2026 @ NeurIPS](https://newinml.github.io/NewInML2026NeurIPS/): "Foreground-Seeded Patch Sampling for 3D Multi-Organelle Segmentation in Volume EM"*

OrganelleNet is a modular 3D volumetric segmentation pipeline built for the [CellMap Segmentation Challenge](https://github.com/janelia-cellmap/cellmap-segmentation-challenge) across 22 FIB-SEM datasets. It addresses severe class imbalance and sparse annotations in 3D biological volumes through foreground-seeded patch extraction with bounded spatial jitter, crop-level data splits, and boundary-aware evaluation (Dice, IoU, HD95).
## Project Structure

```text
organellenet/
├── configs/                     # YAML experiment configs
│   ├── base.yaml                #   Shared defaults
│   ├── static_unet.yaml         #   13-class, no jitter
│   ├── dynamic_unet.yaml        #   13-class, jitter=32
│   └── latest_unet.yaml         #   14-class, jitter=48, Dice-based
├── code/
│   ├── data/                    # Data loading pipeline
│   │   ├── dataset.py           #   PatchDataset (zarr → tensors)
│   │   ├── sampler.py           #   Balanced class sampling
│   │   ├── splits.py            #   Train/val/test split generation
│   │   └── zarr_utils.py        #   Zarr I/O, metadata, extraction
│   ├── models/
│   │   └── unet.py              #   Model factory (MONAI UNet)
│   ├── training/
│   │   ├── trainer.py           #   Training loop (AMP, early stopping, resume)
│   │   └── losses.py            #   Loss factory (DiceCELoss)
│   ├── evaluation/
│   │   ├── evaluator.py         #   Metrics (Dice, IoU, HD95, confusion matrix)
│   │   └── visualize.py         #   Training curves, inference visualization
│   ├── utils/
│   │   ├── config.py            #   YAML config loader with inheritance
│   │   └── paths.py             #   Run directory management
│   ├── train.py                 #   Training entry point
│   ├── evaluate.py              #   Evaluation entry point
│   └── infer.py                 #   Sliding window inference entry point
├── patch_sampling/
│   └── improved.py              # Patch extraction from raw zarr volumes
├── legacy/                      # Original monolithic scripts (preserved)
├── runs/                        # Auto-created experiment output directories
├── configs/                     # YAML experiment configurations
├── commands.md                  # GPU server deployment guide
├── changelog.md                 # Detailed change log
├── requirements.txt             # Python dependencies
└── plan.md                      # Research plan and instructions
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install pyyaml
```

### 2. Train a model

```bash
# Static UNet on GPU 0
python code/train.py --config configs/static_unet.yaml --gpu 0

# Dry run (validate setup without training)
python code/train.py --config configs/static_unet.yaml --dry-run
```

### 3. Evaluate

```bash
python code/evaluate.py \
    --config configs/static_unet.yaml \
    --checkpoint runs/static-unet-13cls-nojitter/ckpts/best_model.pth
```

### 4. Full-crop inference

```bash
python code/infer.py \
    --config configs/static_unet.yaml \
    --checkpoint runs/static-unet-13cls-nojitter/ckpts/best_model.pth \
    --dataset jrc_cos7-1a --crop crop234
```

## Configuration

All behavior is driven by YAML configs. Configs use inheritance:

```yaml
# configs/static_unet.yaml
inherits: base.yaml
experiment_name: static-unet-13cls-nojitter
data:
  max_jitter: 0
model:
  out_channels: 13
```

Only parameters that differ from `base.yaml` need to be specified. See [commands.md](commands.md) for full deployment instructions.

## Model Variants

| Config | Classes | Jitter | Strides | Early Stop | Grad Accum |
|--------|---------|--------|---------|------------|------------|
| `static_unet.yaml` | 13 | 0 | (2,2,2,2) | val_loss | 1 |
| `dynamic_unet.yaml` | 13 | 32 | (2,2,2,2) | val_loss | 1 |
| `latest_unet.yaml` | 14 | 48 | (1,2,2,2) | val_dice | 2 |

## Data

Data is expected in zarr format following the CellMap challenge directory structure at the path configured in `configs/base.yaml`:

```
data_dir/
├── jrc_cos7-1a/
│   └── jrc_cos7-1a.zarr/
│       └── recon-1/
│           ├── em/fibsem-uint8/s0/
│           └── labels/groundtruth/crop*/all/s0/
├── jrc_hela-2/
│   └── ...
└── ... (22 datasets)
``` -->
