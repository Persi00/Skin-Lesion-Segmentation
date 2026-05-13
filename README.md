# 🔬 Skin Lesion Segmentation — Edge-Optimized DeepLabV3+

Binary skin lesion segmentation trained on **ISIC 2018**, exported as a
TorchScript Lite (`.ptl`) model for on-device inference.

---

## Overview

| Property | Detail |
|---|---|
| **Task** | Binary semantic segmentation (lesion / background) |
| **Architecture** | DeepLabV3+ with MobileNetV3-Large backbone |
| **Dataset** | [ISIC 2018 Task 1](https://challenge.isic-archive.com/landing/2018/) |
| **Input resolution** | 512 × 512 |
| **Loss** | Dice Loss |
| **Training framework** | PyTorch Lightning |
| **Export target** | TorchScript Lite (`.ptl`) — Android / iOS ready |

---

## Project Structure

```
.
├── data.py          # Dataset class + Lightning DataModule
├── transforms.py    # Train / validation augmentation pipelines
├── model.py         # LightningModule wrapping DeepLabV3-MobileNetV3
├── loss.py          # Dice loss
├── main.py          # Training entry point
├── tomobile.py      # Export trained checkpoint → .ptl
├── model.ptl        # TorchScript Lite model (ready for on-device inference)
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

**requirements.txt**
```
numpy
pillow
torch
torchvision
lightning
albumentations
```

---

## Data Preparation

Download the ISIC 2018 Task 1 training data and arrange it as follows:

```
project/
├── images/          # ISIC_0024306.jpg, ...
└── labels/          # ISIC_0024306_segmentation.png, ...
```

The `SkinDataModule` auto-splits the dataset into train / validation sets
(default 90 / 10) using a fixed random seed for reproducibility.

---

## Training

Edit the constants at the top of `main.py` if needed:

```python
IMAGES_DIR  = "images"
MASKS_DIR   = "labels"
NUM_CLASSES = 2
BATCH_SIZE  = 4
EPOCHS      = 40
LR          = 2e-4
VAL_SPLIT   = 0.1
SWA_LR      = 1e-4        # Stochastic Weight Averaging LR
SWA_START   = 15 / 40     # Fraction of training before SWA kicks in
```

Then run:

```bash
python main.py
```

Training produces:
- **`lightning_logs/`** — TensorBoard logs (loss curves)
- **`best-XX-X.XXXX.ckpt`** — best checkpoint by `val_loss`
- **`swa_model.pth`** — SWA-averaged weights at the end of training

### Augmentation Pipeline

Training uses an aggressive augmentation strategy built with
**Albumentations** to improve generalization to unseen lesion types and
imaging conditions:

| Transform | Parameters | p |
|---|---|---|
| RandomResizedCrop | 512×512, scale 0.5–1.0, ratio 9:16–16:9 | 1.0 |
| HorizontalFlip | — | 0.5 |
| Rotate | ±15°, border fill 0 | 0.4 |
| Perspective | scale 0.02–0.08 | 0.4 |
| OneOf: blur (MotionBlur / GaussianBlur / MedianBlur / Defocus) | various kernel sizes | 0.6 |
| OneOf: noise (GaussNoise / ISONoise) | std 0.01–0.08 / color shift 0.01–0.05 | 0.5 |
| ImageCompression | quality 30–90 | 0.5 |
| RandomBrightnessContrast | brightness −0.4–+0.2, contrast ±0.3 | 0.6 |
| RandomGamma | gamma 60–140 | 0.4 |
| RandomShadow | 1–2 shadows, 4 vertices | 0.3 |
| HueSaturationValue | hue ±15, sat ±25, val ±15 | 0.5 |
| ChannelShuffle | — | 0.1 |
| Downscale | scale 0.4–0.9 (nearest down, bilinear up) | 0.3 |
| CoarseDropout | 1–6 holes, 2–10% of image each | 0.3 |

Validation uses resize-only (no augmentation) with the same ImageNet
normalization as training.

---

## Mobile Export

A pre-exported **`model.ptl`** is included in the repository and can be
bundled directly into an Android or iOS app using the PyTorch Mobile
runtime — no re-export needed unless you retrain.

To re-export from a new checkpoint, place `best_checkpoint.ckpt` in the
project root and run:

```bash
python tomobile.py
```

`tomobile.py` loads the checkpoint via `SegmentationModel.load_from_checkpoint`,
strips the Lightning wrapper, scripts the bare `DeepLabV3` model with
`torch.jit.script`, and passes it through `optimize_for_mobile`,
producing a fresh `model.ptl`. If your checkpoint has a different
filename, update the path at the top of `tomobile.py`.

### Running Inference on Device

The model expects a single pre-processed tensor:

- **Shape:** `[1, 3, 512, 512]`
- **Dtype:** `float32`
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`

The output is a logit tensor of shape `[1, 2, 512, 512]`. Apply
`argmax(dim=1)` to obtain the binary segmentation mask (1 = lesion,
0 = background).

---

## Architecture Notes

**Why MobileNetV3-Large as backbone?**  
MobileNetV3-Large offers a strong accuracy / latency trade-off on mobile
hardware and is directly supported by `torchvision`'s DeepLabV3
implementation, making it straightforward to script and optimize for
on-device deployment.

**Why Dice Loss?**  
Skin lesion masks are spatially small relative to the full image, making
pixel-wise cross-entropy prone to class imbalance. Dice Loss optimizes
the overlap directly, making it a natural fit for this task.

**Why SWA?**  
Stochastic Weight Averaging broadens the loss basin, typically yielding
better generalization and smoother decision boundaries — particularly
valuable when the training set is limited in size.

---

## License

**Code and model weights:** [Apache License 2.0](LICENSE) — free to use, modify, and distribute, including commercially, with attribution. Includes an explicit patent grant.

**Training data:** ISIC 2018 images are released under [CC0 1.0 (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/), placing no restrictions on downstream use.

**Dependencies:** `torchvision` is BSD-3-Clause licensed; `lightning` is Apache 2.0. Neither imposes copyleft obligations.
