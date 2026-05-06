"""
train.py
========
Step 1 of the upgraded SAR Glacier Melt Detection pipeline.

This script:
  1. Loads the Sen1Floods11 hand-labeled subset (S1 + Label GeoTIFFs).
  2. Trains a U-Net (EfficientNet-B0 encoder) to detect water in SAR imagery.
  3. Applies overfitting prevention: early stopping, dropout, and physical
     augmentations (flips + 90° rotations only — never altering pixel values).
  4. Logs train/val loss, IoU, and F1 per epoch to a CSV file.
  5. Saves the best model weights to `checkpoints/unet_best.pth`.

Usage
-----
  python src/train.py --data_dir data/sen1floods11 --epochs 20

Directory layout expected
-------------------------
  data/sen1floods11/
    v1.1/
      data/
        flood_events/
          HandLabeled/
            S1Hand/      ← SAR images  (*.tif, single-band or VV+VH 2-band)
            LabelHand/   ← Binary masks (*.tif, 0=no-water, 1=water, 255=invalid)

Download instructions
---------------------
  Full dataset: https://github.com/cloudtostreet/Sen1Floods11
  Manual download of only hand-labeled S1 and labels:
    gsutil -m cp -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand .
    gsutil -m cp -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand .

  If you do not have gsutil, the README provides direct Google Drive links.
"""

import os
import csv
import glob
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import rasterio
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.unet_model import build_unet, DiceBCELoss, get_device


# ---------------------------------------------------------------------------
# CONFIGURATION (overridable via CLI args)
# ---------------------------------------------------------------------------

DEFAULT_DATA_DIR   = "data/sen1floods11"
DEFAULT_EPOCHS     = 20
DEFAULT_BATCH_SIZE = 8        # fits comfortably in M4 Mac unified memory at 512x512
DEFAULT_LR         = 1e-4
DEFAULT_PATIENCE   = 4        # early-stopping patience (epochs with no val IoU gain)
DEFAULT_CHECKPOINT = "checkpoints/unet_best.pth"
DEFAULT_LOG_CSV    = "logs/training_log.csv"
TILE_SIZE          = 512
INVALID_LABEL      = 255      # Sen1Floods11 uses 255 for pixels without a label


# ---------------------------------------------------------------------------
# AUGMENTATION PIPELINES
# ---------------------------------------------------------------------------
# Physical rule: ONLY geometric transforms are allowed on SAR data.
# Photometric jitter (brightness/contrast) would corrupt the physical
# radar backscatter values that the model needs to learn.

def get_train_augmentations() -> A.Compose:
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),   # 90° only — satellite is nadir-looking
        # ToTensorV2 converts numpy (H, W, C) → torch (C, H, W)
        ToTensorV2(),
    ])


def get_val_augmentations() -> A.Compose:
    return A.Compose([ToTensorV2()])


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

class Sen1Floods11Dataset(Dataset):
    """
    PyTorch Dataset for the Sen1Floods11 Hand-Labeled subset.

    Each sample returns:
      image  : Tensor (1, H, W)  — SAR VV band, normalised to [0, 1]
      mask   : Tensor (1, H, W)  — binary water mask {0, 1}

    Invalid pixels (label=255) in the mask are set to 0 (treated as no-water)
    so they don't contribute to a wrong gradient — a common convention.

    Parameters
    ----------
    s1_dir   : Path to the S1Hand folder containing *.tif SAR images.
    lbl_dir  : Path to the LabelHand folder containing *.tif label masks.
    transform: Albumentations Compose pipeline.
    """

    # Sentinel-1 VV band backscatter physical range (in dB after conversion).
    DB_MIN = -30.0
    DB_MAX =   0.0

    def __init__(self, s1_dir: str, lbl_dir: str, transform=None):
        self.s1_paths  = sorted(glob.glob(os.path.join(s1_dir,  "*.tif")))
        self.lbl_paths = sorted(glob.glob(os.path.join(lbl_dir, "*.tif")))

        if len(self.s1_paths) == 0:
            raise FileNotFoundError(
                f"No .tif files found in {s1_dir}.\n"
                "Please download the S1Hand folder from the Sen1Floods11 dataset.\n"
                "See: https://github.com/cloudtostreet/Sen1Floods11"
            )

        if len(self.s1_paths) != len(self.lbl_paths):
            raise ValueError(
                f"Mismatch: {len(self.s1_paths)} S1 images vs "
                f"{len(self.lbl_paths)} labels.  Check your data directory."
            )

        self.transform = transform
        print(f"  Dataset: {len(self.s1_paths)} image-mask pairs found.")

    def __len__(self) -> int:
        return len(self.s1_paths)

    def __getitem__(self, idx: int):
        # ---- Load SAR image ------------------------------------------------
        with rasterio.open(self.s1_paths[idx]) as src:
            img = src.read()          # shape: (bands, H, W)

        # Sen1Floods11 S1Hand images contain VV and VH (2 bands).
        # We use only band 0 (VV) as it is most sensitive to surface moisture.
        if img.shape[0] >= 2:
            vv = img[0].astype(np.float64)
        else:
            vv = img[0].astype(np.float64)

        # Sen1Floods11 images are ALREADY in Decibels (dB).
        # We just need to clip to our range and normalise to [0, 1].
        vv = np.clip(vv, self.DB_MIN, self.DB_MAX)
        vv = (vv - self.DB_MIN) / (self.DB_MAX - self.DB_MIN)
        vv = np.nan_to_num(vv, nan=0.0).astype(np.float32)

        # ---- Load label mask -----------------------------------------------
        with rasterio.open(self.lbl_paths[idx]) as src:
            lbl = src.read(1).astype(np.int16)   # shape: (H, W)

        # Replace invalid (255) → 0.  Clip to [0, 1].
        lbl = np.where(lbl == INVALID_LABEL, 0, lbl)
        lbl = np.clip(lbl, 0, 1).astype(np.float32)

        # ---- Resize if needed (ensure consistent tile size) ----------------
        if vv.shape[0] != TILE_SIZE or vv.shape[1] != TILE_SIZE:
            from skimage.transform import resize as sk_resize
            vv  = sk_resize(vv,  (TILE_SIZE, TILE_SIZE), preserve_range=True).astype(np.float32)
            lbl = sk_resize(lbl, (TILE_SIZE, TILE_SIZE), order=0, preserve_range=True).astype(np.float32)

        # ---- Albumentations expects (H, W, C) for image, (H, W) for mask --
        vv_hwc = vv[:, :, np.newaxis]   # (H, W, 1)

        if self.transform:
            transformed = self.transform(image=vv_hwc, mask=lbl)
            vv_t  = transformed["image"].float()   # (1, H, W) after ToTensorV2
            lbl_t = transformed["mask"].unsqueeze(0).float()  # (1, H, W)
        else:
            vv_t  = torch.from_numpy(vv_hwc).permute(2, 0, 1).float()
            lbl_t = torch.from_numpy(lbl).unsqueeze(0).float()

        return vv_t, lbl_t


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------

def compute_iou_f1(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """
    Compute binary IoU and F1-score from raw logits and ground-truth masks.

    Returns (iou, f1) as Python floats.
    """
    probs = torch.sigmoid(logits).detach()
    preds = (probs > threshold).float()
    tgts  = targets.float()

    tp = (preds * tgts).sum()
    fp = (preds * (1 - tgts)).sum()
    fn = ((1 - preds) * tgts).sum()

    iou = (tp / (tp + fp + fn + 1e-8)).item()
    f1  = (2 * tp / (2 * tp + fp + fn + 1e-8)).item()

    return iou, f1


# ---------------------------------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------------------------------

def train(args):
    device = get_device()
    print(f"\n{'='*60}")
    print(f"  SAR U-Net Training  —  Device: {device}")
    print(f"{'='*60}\n")

    # ---- Locate S1 and Label directories -----------------------------------
    s1_dir  = os.path.join(args.data_dir, "S1Hand")
    lbl_dir = os.path.join(args.data_dir, "LabelHand")

    if not os.path.isdir(s1_dir):
        raise FileNotFoundError(
            f"S1Hand directory not found at: {s1_dir}\n"
            "Expected layout: <data_dir>/S1Hand/*.tif and <data_dir>/LabelHand/*.tif\n"
            "See the train.py docstring for download instructions."
        )

    # ---- Build datasets ----------------------------------------------------
    full_dataset = Sen1Floods11Dataset(
        s1_dir=s1_dir, lbl_dir=lbl_dir, transform=None
    )

    n_total = len(full_dataset)
    n_val   = max(1, int(0.20 * n_total))    # 20% validation
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply separate augmentation pipelines
    train_ds.dataset.transform = get_train_augmentations()

    # We need val dataset without augmentation — create a fresh dataset object
    val_dataset = Sen1Floods11Dataset(
        s1_dir=s1_dir, lbl_dir=lbl_dir, transform=get_val_augmentations()
    )
    # Manually assign the same indices as the split
    val_indices = val_ds.indices
    val_subset  = torch.utils.data.Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False
    )

    print(f"  Train samples : {n_train}")
    print(f"  Val   samples : {n_val}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Max epochs    : {args.epochs}")
    print(f"  Early stopping: patience={args.patience}\n")

    # ---- Model, loss, optimiser, scheduler ---------------------------------
    model     = build_unet(dropout_rate=0.2).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # ---- CSV logger --------------------------------------------------------
    os.makedirs(os.path.dirname(args.log_csv) or "logs", exist_ok=True)
    log_path = args.log_csv
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_iou", "val_f1", "lr", "epoch_time_s"])

    # ---- Checkpoint dir ----------------------------------------------------
    os.makedirs(os.path.dirname(args.checkpoint) or "checkpoints", exist_ok=True)

    # ---- Training state ----------------------------------------------------
    best_val_iou   = -1.0
    no_improve_cnt = 0

    # ====================================================================== #
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # ------------------------------------------------------------------ #
        # TRAIN
        # ------------------------------------------------------------------ #
        model.train()
        train_loss_accum = 0.0

        for imgs, masks in tqdm(train_loader, desc=f"[Epoch {epoch:03d}] Train", leave=False):
            imgs  = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item() * imgs.size(0)

        avg_train_loss = train_loss_accum / n_train

        # ------------------------------------------------------------------ #
        # VALIDATION
        # ------------------------------------------------------------------ #
        model.eval()
        val_loss_accum = 0.0
        val_iou_accum  = 0.0
        val_f1_accum   = 0.0
        n_val_batches  = 0

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"[Epoch {epoch:03d}] Val  ", leave=False):
                imgs  = imgs.to(device)
                masks = masks.to(device)

                logits = model(imgs)
                loss   = criterion(logits, masks)

                iou, f1 = compute_iou_f1(logits, masks)

                val_loss_accum += loss.item() * imgs.size(0)
                val_iou_accum  += iou
                val_f1_accum   += f1
                n_val_batches  += 1

        avg_val_loss = val_loss_accum / n_val
        avg_val_iou  = val_iou_accum  / max(n_val_batches, 1)
        avg_val_f1   = val_f1_accum   / max(n_val_batches, 1)
        current_lr   = optimizer.param_groups[0]["lr"]
        epoch_time   = time.time() - epoch_start

        print(
            f"  Epoch {epoch:03d}/{args.epochs}  "
            f"train_loss={avg_train_loss:.4f}  "
            f"val_loss={avg_val_loss:.4f}  "
            f"val_iou={avg_val_iou:.4f}  "
            f"val_f1={avg_val_f1:.4f}  "
            f"lr={current_lr:.2e}  "
            f"time={epoch_time:.1f}s"
        )

        # ---- CSV log -------------------------------------------------------
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                round(avg_train_loss, 6),
                round(avg_val_loss,   6),
                round(avg_val_iou,    6),
                round(avg_val_f1,     6),
                round(current_lr,     8),
                round(epoch_time,     2),
            ])

        # ---- LR scheduler (based on val IoU) -------------------------------
        scheduler.step(avg_val_iou)

        # ---- Save best checkpoint ------------------------------------------
        if avg_val_iou > best_val_iou:
            best_val_iou = avg_val_iou
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "val_iou":      best_val_iou,
                "val_f1":       avg_val_f1,
                "val_loss":     avg_val_loss,
            }, args.checkpoint)
            print(f"  ✓ New best IoU={best_val_iou:.4f} — checkpoint saved → {args.checkpoint}")
            no_improve_cnt = 0
        else:
            no_improve_cnt += 1
            print(f"  No improvement for {no_improve_cnt}/{args.patience} epoch(s).")

        # ---- Early stopping ------------------------------------------------
        if no_improve_cnt >= args.patience:
            print(f"\n  ⚑ Early stopping triggered after {epoch} epochs.  "
                  f"Best val IoU: {best_val_iou:.4f}")
            break

    # ====================================================================== #

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best val IoU : {best_val_iou:.4f}")
    print(f"  Checkpoint   : {args.checkpoint}")
    print(f"  Training log : {log_path}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a U-Net on Sen1Floods11 hand-labeled SAR data."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Root directory containing S1Hand/ and LabelHand/ sub-folders.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Maximum training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Mini-batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"Initial learning rate (default: {DEFAULT_LR}).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Early-stopping patience in epochs (default: {DEFAULT_PATIENCE}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"Output path for the best model weights (default: {DEFAULT_CHECKPOINT}).",
    )
    parser.add_argument(
        "--log_csv",
        type=str,
        default=DEFAULT_LOG_CSV,
        help=f"Path to write the per-epoch CSV training log (default: {DEFAULT_LOG_CSV}).",
    )

    args = parser.parse_args()
    train(args)
