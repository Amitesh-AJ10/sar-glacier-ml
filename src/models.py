"""
models.py
=========
Phase 2 of the SAR Glacier Change Detection Pipeline.

Implements three change-detection strategies so we can compare them:

  1. OtsuDetector       — Classical baseline using image differencing
                          + Gaussian blur (speckle reduction) + Otsu threshold.

  2. ResNetDetector     — Unsupervised deep learning using a pre-trained
                          ResNet-18 encoder.  Extracts feature maps for
                          the "before" and "after" images and computes the
                          cosine distance between them as a change map.

  3. MobileNetDetector  — Same unsupervised approach but using MobileNetV3-Small,
                          a much lighter-weight model designed for efficiency.
                          Good for comparing accuracy vs. speed trade-offs.

All models are *unsupervised* — no labelled ground truth is needed because:
  - We do not have reference glacier outlines for this exact tile.
  - Change detection can be framed as "where do two signals disagree?"
  - The deep models leverage features learned on ImageNet, which capture
    texture and structure patterns that transfer surprisingly well to SAR.

Usage example (called by evaluate.py and app.py):
    from src.models import OtsuDetector, ResNetDetector, MobileNetDetector

    otsu_mask       = OtsuDetector().detect(before_arr, after_arr)
    resnet_map      = ResNetDetector().detect(before_arr, after_arr)
    mobilenet_map   = MobileNetDetector().detect(before_arr, after_arr)
"""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu


# ---------------------------------------------------------------------------
# DEVICE SELECTION
# ---------------------------------------------------------------------------
# Prefer Apple's MPS (Metal Performance Shaders) backend on M-series Macs
# for GPU acceleration.  Fall back to CUDA (NVIDIA) or CPU.

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = _get_device()
print(f"[models.py] Using compute device: {DEVICE}")


# ---------------------------------------------------------------------------
# SHARED HELPER: IMAGE → TENSOR
# ---------------------------------------------------------------------------

def _arr_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Convert a 2-D float32 numpy array (H, W) into a 4-D tensor (1, 3, H, W)
    suitable for feeding into a torchvision CNN.

    SAR images are single-channel (grayscale), but ImageNet-pretrained CNNs
    expect 3-channel (RGB) input.  We replicate the single band across all
    three channels — this is a standard trick for transfer learning on
    grayscale data.

    We also apply the standard ImageNet normalisation that the pretrained
    weights were trained with (mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]).  Without this, the feature magnitudes would
    be off and the cosine distances would be noisy.
    """
    # Stack the 2D array into 3 identical channels → (3, H, W)
    rgb = np.stack([arr, arr, arr], axis=0)

    # Convert to torch tensor and add batch dimension → (1, 3, H, W)
    tensor = torch.from_numpy(rgb).unsqueeze(0).float()

    # ImageNet normalisation
    normalise = T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    tensor = normalise(tensor)

    return tensor.to(device)


# ---------------------------------------------------------------------------
# MODEL 1 — OTSU DETECTOR (Classical Baseline)
# ---------------------------------------------------------------------------

class OtsuDetector:
    """
    Classical change detection via pixel-wise image differencing + Otsu's method.

    Pipeline:
      1. Compute the absolute difference:  diff = |after - before|
         High values in 'diff' indicate pixels that changed significantly
         between the two SAR acquisitions.

      2. Apply a Gaussian blur (sigma=1.5) to reduce SAR speckle noise.
         Speckle is a salt-and-pepper granular noise inherent to coherent
         radar imaging.  Blurring averages it out without losing broad
         structure.

      3. Otsu's thresholding automatically finds the intensity value that
         minimises intra-class variance (i.e., best separates "changed"
         from "unchanged" pixels).  It returns a binary mask.

    Returns
    -------
    Binary numpy array, same shape as inputs.
      1 = changed (likely glacier melt / ice loss)
      0 = unchanged
    """

    def __init__(self, gaussian_sigma: float = 1.5):
        """
        Parameters
        ----------
        gaussian_sigma : float
            Controls the blur radius.  Larger values reduce speckle more
            aggressively but may smooth out fine change boundaries.
            1.0–2.0 is typically a good range for Sentinel-1 data.
        """
        self.sigma = gaussian_sigma

    def detect(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """
        Run Otsu change detection.

        Parameters
        ----------
        before, after : np.ndarray (H, W), float32, range [0, 1]

        Returns
        -------
        mask : np.ndarray (H, W), uint8 — binary change map
        """
        print("[OtsuDetector] Computing difference image …")
        diff = np.abs(after.astype(np.float64) - before.astype(np.float64))

        print(f"[OtsuDetector] Applying Gaussian blur (σ={self.sigma}) …")
        diff_smooth = gaussian_filter(diff, sigma=self.sigma)

        print("[OtsuDetector] Running Otsu thresholding …")
        thresh = threshold_otsu(diff_smooth)
        mask = (diff_smooth > thresh).astype(np.uint8)

        changed_pct = 100.0 * mask.sum() / mask.size
        print(f"[OtsuDetector] Threshold: {thresh:.4f} | Changed pixels: {changed_pct:.1f}%")

        return mask


# ---------------------------------------------------------------------------
# MODEL 2 — RESNET-18 DEEP FEATURE DETECTOR (Advanced)
# ---------------------------------------------------------------------------

class ResNetDetector:
    """
    Unsupervised change detection using deep features from a pretrained ResNet-18.

    How it works:
      1. Load ResNet-18 pretrained on ImageNet and strip the classification
         head (fully connected layer).  We only need the convolutional
         feature extractor.

      2. Hook into an intermediate layer (layer2) to get spatial feature maps.
         Using an early-to-mid layer preserves spatial resolution and captures
         both low-level texture and mid-level structural patterns — both
         relevant for glacier surface change.

      3. Run both images through the encoder to get feature tensors
         of shape (1, C, H', W').

      4. Compute pixel-wise cosine distance between the two feature maps:
            cosine_similarity = (A · B) / (|A| × |B|)
            distance = 1 - cosine_similarity
         High distance → features are very different → likely changed.

      5. Upsample the distance map back to the original image resolution
         using bilinear interpolation.

      6. Normalise to [0, 1] for consistent visualisation.

    Why cosine distance rather than L2?
      Cosine distance ignores magnitude and focuses purely on the *direction*
      of feature vectors.  This makes it robust to overall brightness
      differences between winter and summer scenes.
    """

    def __init__(self):
        print("[ResNetDetector] Loading pretrained ResNet-18 …")
        # Load the pretrained model
        base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)

        # We want features from 'layer2' — shape (B, 128, H/8, W/8).
        # This is deep enough to encode texture but retains spatial structure.
        self.encoder = torch.nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,   # ← output here
        ).to(DEVICE).eval()   # .eval() disables dropout / batch-norm training mode

        print(f"[ResNetDetector] Model ready on {DEVICE}.")

    @torch.no_grad()   # disable gradient computation — we are only doing inference
    def detect(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """
        Extract features and compute cosine distance map.

        Parameters
        ----------
        before, after : np.ndarray (H, W), float32, range [0, 1]

        Returns
        -------
        dist_map : np.ndarray (H, W), float32 — normalised change intensity map
        """
        H, W = before.shape

        print("[ResNetDetector] Converting images to tensors …")
        t_before = _arr_to_tensor(before, DEVICE)
        t_after  = _arr_to_tensor(after,  DEVICE)

        print("[ResNetDetector] Extracting feature maps …")
        feat_before = self.encoder(t_before)  # shape: (1, 128, H', W')
        feat_after  = self.encoder(t_after)

        print("[ResNetDetector] Computing cosine distance …")
        # F.cosine_similarity operates along dim=1 (the channel dimension).
        # Output shape: (1, H', W')
        cos_sim = F.cosine_similarity(feat_before, feat_after, dim=1)
        dist    = 1.0 - cos_sim  # convert similarity to distance

        # Upsample from feature-map resolution back to original image size.
        dist_upsampled = F.interpolate(
            dist.unsqueeze(1),              # add channel dim: (1, 1, H', W')
            size=(H, W),
            mode="bilinear",
            align_corners=False
        ).squeeze().cpu().numpy()           # back to numpy (H, W)

        # Normalise to [0, 1] for consistent comparison with other models.
        d_min, d_max = dist_upsampled.min(), dist_upsampled.max()
        if d_max - d_min > 1e-8:
            dist_norm = (dist_upsampled - d_min) / (d_max - d_min)
        else:
            dist_norm = np.zeros_like(dist_upsampled)

        changed_pct = 100.0 * (dist_norm > 0.5).sum() / dist_norm.size
        print(f"[ResNetDetector] Done.  Pixels > 0.5 threshold: {changed_pct:.1f}%")

        return dist_norm.astype(np.float32)


# ---------------------------------------------------------------------------
# MODEL 3 — MOBILENETV3 DEEP FEATURE DETECTOR (Advanced, Lightweight)
# ---------------------------------------------------------------------------

class MobileNetDetector:
    """
    Unsupervised change detection using deep features from a pretrained
    MobileNetV3-Small.

    Identical strategy to ResNetDetector, but the backbone is MobileNetV3-Small:
      - ~2.5M parameters vs ResNet-18's ~11M.
      - ~5× fewer FLOPs → faster inference on CPU or MPS.
      - Trade-off: slightly shallower features may miss subtle textural changes.

    This lets us answer: "Is the heavier ResNet worth the extra compute for
    this task?"

    We hook into an early inverted-residual block to get spatial feature maps.
    """

    def __init__(self):
        print("[MobileNetDetector] Loading pretrained MobileNetV3-Small …")
        base = tv_models.mobilenet_v3_small(
            weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT
        )

        # MobileNetV3's feature extractor lives in `base.features`.
        # We take the first 5 blocks (out of 13) for a mid-level feature map
        # that still has reasonable spatial resolution.
        self.encoder = base.features[:5].to(DEVICE).eval()

        print(f"[MobileNetDetector] Model ready on {DEVICE}.")

    @torch.no_grad()
    def detect(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """
        Extract MobileNetV3 features and compute cosine distance map.

        Parameters
        ----------
        before, after : np.ndarray (H, W), float32, range [0, 1]

        Returns
        -------
        dist_map : np.ndarray (H, W), float32 — normalised change intensity map
        """
        H, W = before.shape

        print("[MobileNetDetector] Converting images to tensors …")
        t_before = _arr_to_tensor(before, DEVICE)
        t_after  = _arr_to_tensor(after,  DEVICE)

        print("[MobileNetDetector] Extracting feature maps …")
        feat_before = self.encoder(t_before)
        feat_after  = self.encoder(t_after)

        print("[MobileNetDetector] Computing cosine distance …")
        cos_sim = F.cosine_similarity(feat_before, feat_after, dim=1)
        dist    = 1.0 - cos_sim

        dist_upsampled = F.interpolate(
            dist.unsqueeze(1),
            size=(H, W),
            mode="bilinear",
            align_corners=False
        ).squeeze().cpu().numpy()

        # Normalise to [0, 1]
        d_min, d_max = dist_upsampled.min(), dist_upsampled.max()
        if d_max - d_min > 1e-8:
            dist_norm = (dist_upsampled - d_min) / (d_max - d_min)
        else:
            dist_norm = np.zeros_like(dist_upsampled)

        changed_pct = 100.0 * (dist_norm > 0.5).sum() / dist_norm.size
        print(f"[MobileNetDetector] Done.  Pixels > 0.5 threshold: {changed_pct:.1f}%")

        return dist_norm.astype(np.float32)
