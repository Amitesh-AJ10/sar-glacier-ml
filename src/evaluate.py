"""
evaluate.py
===========
Phase 3 of the SAR Glacier Change Detection Pipeline.

Responsible for:
  - Loading the preprocessed "before" and "after" GeoTIFFs from disk.
  - Running all three change-detection models (Otsu, ResNet-18, MobileNetV3).
  - Generating a single comparison figure (`results.png`) with a 1×5 panel:

        [Before] [After] [Otsu mask] [ResNet map] [MobileNet map]

  - Printing a summary table comparing the "area changed" % from each model.

Why qualitative evaluation?
  We do not have ground-truth glacier change masks for this exact tile.
  In real-world remote sensing, acquiring pixel-accurate labels requires
  field surveys or manual photointerpretation — both are out of scope here.
  Visual inspection of the change maps against the raw images is the standard
  first validation step used in the research literature.

Run this after data_loader.py has produced before.tif / after.tif:
    python src/evaluate.py
"""

import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import rasterio

# Add the project root to sys.path so we can import from src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import OtsuDetector, ResNetDetector, MobileNetDetector


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

DATA_DIR   = "data"
BEFORE_TIF = os.path.join(DATA_DIR, "before.tif")
AFTER_TIF  = os.path.join(DATA_DIR, "after.tif")
OUTPUT_PNG = "results.png"

# Colourmap choices for the change-intensity maps from the deep models.
# 'hot' maps 0→black (no change) to white→yellow→red (high change).
CMAP_CHANGE = "hot"


# ---------------------------------------------------------------------------
# HELPER: LOAD A GEOTIFF BAND AS A 2-D NUMPY ARRAY
# ---------------------------------------------------------------------------

def load_tif(path: str) -> np.ndarray:
    """
    Open a single-band GeoTIFF and return its data as a 2-D float32 array.
    Raises a clear error if the file is missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cannot find {path}.\n"
            "Please run `python src/data_loader.py` first."
        )

    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)  # band 1 → (H, W)

    print(f"  Loaded {path}  shape={arr.shape}  "
          f"min={arr.min():.4f}  max={arr.max():.4f}")
    return arr


# ---------------------------------------------------------------------------
# HELPER: GENERATE AND SAVE THE COMPARISON FIGURE
# ---------------------------------------------------------------------------

def make_comparison_figure(
    before: np.ndarray,
    after:  np.ndarray,
    otsu_mask:      np.ndarray,
    resnet_map:     np.ndarray,
    mobilenet_map:  np.ndarray,
    save_path: str,
) -> None:
    """
    Draw a 1-row × 5-column figure comparing the input images and all
    three change maps, and save it as a PNG.

    Layout:
      col 0 — Before image (Jan 2023, winter/ice)
      col 1 — After image  (Jul 2023, summer/melt)
      col 2 — Otsu binary mask (white = changed)
      col 3 — ResNet-18 change intensity (brighter = more changed)
      col 4 — MobileNetV3 change intensity (brighter = more changed)
    """
    fig, axes = plt.subplots(
        nrows=1, ncols=5,
        figsize=(22, 5),
        constrained_layout=True,
    )

    fig.suptitle(
        "SAR Glacier Change Detection — Gangotri Region\n"
        "Before: Jan 2023  |  After: Jul 2023  |  Band: VV (Sentinel-1 RTC)",
        fontsize=13, fontweight="bold"
    )

    # ---- col 0: Before ----
    axes[0].imshow(before, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Before\n(Jan 2023 — frozen)", fontsize=10)
    axes[0].axis("off")

    # ---- col 1: After ----
    axes[1].imshow(after, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("After\n(Jul 2023 — melt season)", fontsize=10)
    axes[1].axis("off")

    # ---- col 2: Otsu binary mask ----
    # Binary: 0 = unchanged, 1 = changed.
    # We overlay a semi-transparent red mask on top of the "after" image
    # so the spatial context is visible.
    axes[2].imshow(after, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(
        np.where(otsu_mask, 1, np.nan),   # only colour the changed pixels
        cmap="Reds", alpha=0.6, vmin=0, vmax=1
    )
    changed_otsu = 100.0 * otsu_mask.sum() / otsu_mask.size
    axes[2].set_title(
        f"Otsu Threshold\n({changed_otsu:.1f}% changed)", fontsize=10
    )
    axes[2].axis("off")

    # ---- col 3: ResNet-18 change map ----
    # Continuous map [0, 1] — higher values indicate semantically larger change.
    im3 = axes[3].imshow(resnet_map, cmap=CMAP_CHANGE, vmin=0, vmax=1)
    changed_resnet = 100.0 * (resnet_map > 0.5).sum() / resnet_map.size
    axes[3].set_title(
        f"ResNet-18\n({changed_resnet:.1f}% above 0.5)", fontsize=10
    )
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label="Change intensity")

    # ---- col 4: MobileNetV3 change map ----
    im4 = axes[4].imshow(mobilenet_map, cmap=CMAP_CHANGE, vmin=0, vmax=1)
    changed_mn = 100.0 * (mobilenet_map > 0.5).sum() / mobilenet_map.size
    axes[4].set_title(
        f"MobileNetV3-Small\n({changed_mn:.1f}% above 0.5)", fontsize=10
    )
    axes[4].axis("off")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04, label="Change intensity")

    # Save at high resolution so the figure is print-quality.
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  ✓ Saved comparison figure → {save_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  SAR Glacier Change Detection — Evaluation")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------------------
    print("\n[Step 1] Loading GeoTIFFs from disk …")
    before = load_tif(BEFORE_TIF)
    after  = load_tif(AFTER_TIF)

    # Confirm the two scenes have the same spatial extent.
    if before.shape != after.shape:
        print(f"  ⚠ Shape mismatch: before={before.shape}, after={after.shape}")
        print("  Resizing 'after' to match 'before' …")
        from skimage.transform import resize
        after = resize(after, before.shape, preserve_range=True).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. RUN ALL THREE MODELS
    # ------------------------------------------------------------------
    print("\n[Step 2] Running Otsu Detector …")
    otsu_mask = OtsuDetector(gaussian_sigma=1.5).detect(before, after)

    print("\n[Step 3] Running ResNet-18 Detector …")
    resnet_map = ResNetDetector().detect(before, after)

    print("\n[Step 4] Running MobileNetV3 Detector …")
    mobilenet_map = MobileNetDetector().detect(before, after)

    # ------------------------------------------------------------------
    # 3. PRINT SUMMARY TABLE
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  {'Model':<22}  {'Changed%':>10}")
    print("  " + "-" * 36)
    print(f"  {'Otsu (binary mask)':<22}  {100*otsu_mask.sum()/otsu_mask.size:>9.1f}%")
    print(f"  {'ResNet-18 (>0.5)':<22}  {100*(resnet_map>0.5).sum()/resnet_map.size:>9.1f}%")
    print(f"  {'MobileNetV3 (>0.5)':<22}  {100*(mobilenet_map>0.5).sum()/mobilenet_map.size:>9.1f}%")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 4. GENERATE AND SAVE COMPARISON FIGURE
    # ------------------------------------------------------------------
    print("\n[Step 5] Generating comparison figure …")
    make_comparison_figure(
        before, after, otsu_mask, resnet_map, mobilenet_map, OUTPUT_PNG
    )

    print("\n✓ Evaluation complete.")
    print(f"  Open '{OUTPUT_PNG}' to inspect the results visually.")
    print("  Next step → start the web UI:  uvicorn src.app:app --reload")
