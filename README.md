# U-Net: Cell Boundary Detection

Reproduction of [U-Net (Ronneberger et al., MICCAI 2015)](https://arxiv.org/abs/1505.04597) for cell membrane segmentation.

## Project Structure

```
Unet/
├── data/raw/                 # ISBI 2012 dataset
├── papers/                   # Original paper PDF
├── src/
│   ├── data/
│   │   ├── dataset.py        # Dataset + DataLoader
│   │   └── transform.py      # Data augmentation
│   ├── models/
│   │   ├── layers.py         # DoubleConv / DownSample / UpSample
│   │   ├── unet.py           # U-Net model
│   │   └── loss.py           # DiceLoss / BCEDiceLoss
│   └── utils/                # (reserved) Metrics & visualization
├── scripts/
│   ├── train.py              # Training script
│   └── pred.py               # Inference & visualization
└── checkpoints/              # Saved model weights
```

## Setup

```bash
conda create -n unet python=3.10
conda activate unet
pip install -r requirements.txt
```

## Dataset

**ISBI 2012 EM Segmentation Challenge** — ssTEM images of Drosophila VNC, 30 training slices (512×512) with binary membrane labels.

Download: https://downloads.imagej.net/ISBI-2012-challenge.zip

Extract into `data/raw/`:
```
train-volume.tif     # 30 training images
train-labels.tif     # 30 training labels
test-volume.tif      # 30 test images
test-labels.tif      # 30 test labels
```

## Training

```bash
python scripts/train.py
```

Configuration:

| Parameter | Value |
|-----------|-------|
| Model | UNet(base_channels=64) |
| Loss | BCE + Dice |
| Optimizer | Adam, lr=1e-4 |
| Augmentation | Rotate/Flip + ElasticTransform(α=40, σ=15) |
| Normalization | mean=0.4948, std=0.1726 |
| Epochs | 300 (early stopping, patience=30) |

## Inference

```bash
python scripts/pred.py
```

Generates a 4-panel figure: original image / ground truth / predicted probability map / overlay.

## Results

| Round | Changes | Val Loss | Test Dice |
|-------|---------|----------|-----------|
| 1 | Baseline | 0.4064 | — |
| 2 | + Model saving | 0.4084 | ~0.75 |
| 3 | + ElasticTransform + correct normalization | 0.3416 | ~0.75 |
| 4 | + α=40/σ=15 + 300 epochs + early stopping | **0.2976** | **0.8051** |

Training stopped at epoch 235 (early stopping). Final test Dice: **0.8051** (mean over 30 images).

## Lessons Learned

1. **With `padding=1`, upsampled features can be larger than skip connections** — use `F.interpolate` to align sizes, not `F.pad`.
2. **Apply the same normalization at inference** — `(x - mean) / std`, or the input distribution will mismatch.
3. **Binarization threshold barely matters** — model outputs are near 0 or 1; Dice stays ~0.80 across thresholds 0.1–0.85.
4. **Elastic deformation is critical for small datasets** — without it, best Val Loss was 0.41; with it, 0.30.
5. **`BCEWithLogitsLoss` includes sigmoid internally** — at inference time, manually apply `torch.sigmoid(pred)`.

## Reference

- Paper: [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- Dataset: https://downloads.imagej.net/ISBI-2012-challenge.zip
