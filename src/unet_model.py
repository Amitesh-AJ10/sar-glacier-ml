"""
unet_model.py
=============
U-Net model definition for SAR water / glacier-melt detection.

Uses segmentation-models-pytorch (SMP) to construct a U-Net with a
lightweight encoder.  The model outputs a single-channel probability
map (sigmoid activated) where high values indicate water / melt.

Architecture overview
---------------------
Input  : (B, 1, H, W)  — single-channel SAR VV backscatter, normalised [0, 1]
Encoder: EfficientNet-B0 (pre-trained on ImageNet, adapted for 1-channel input)
Decoder: U-Net decoder with skip connections
Output : (B, 1, H, W)  — pixel-wise water probability [0, 1]

Why EfficientNet-B0?
--------------------
* 5.3 M parameters — small enough to train in <30 min on M4 Mac MPS.
* Good multi-scale feature extraction via compound scaling.
* SMP's `in_channels=1` trick replicates the single SAR channel into 3
  imaginary channels via a learned 1×1 conv at the stem — keeping the
  pre-trained weights intact while accepting grayscale input.
"""

import torch
import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
except ImportError as e:
    raise ImportError(
        "segmentation_models_pytorch is required.  "
        "Install it with:  pip install segmentation-models-pytorch"
    ) from e


# ---------------------------------------------------------------------------
# DEVICE HELPER
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Return the best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# MODEL FACTORY
# ---------------------------------------------------------------------------

def build_unet(
    encoder_name: str = "efficientnet-b0",
    encoder_weights: str = "imagenet",
    in_channels: int = 1,
    dropout_rate: float = 0.2,
) -> nn.Module:
    """
    Construct a U-Net via SMP.

    Parameters
    ----------
    encoder_name    : SMP encoder identifier (default: efficientnet-b0).
    encoder_weights : Pre-trained weights to load ('imagenet' or None).
    in_channels     : Number of input channels (1 for single-pol SAR VV).
    dropout_rate    : Dropout applied inside the decoder blocks (0 = off).

    Returns
    -------
    model : nn.Module — untrained U-Net (call .train() / .eval() as needed).
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,              # binary: water vs. non-water
        activation=None,        # raw logits; we apply sigmoid in loss / post-process
        decoder_use_batchnorm=True,
    )

    # Inject dropout into decoder blocks for regularisation.
    # SMP decoder blocks are nn.Sequential chains — we append a Dropout layer.
    if dropout_rate > 0:
        _inject_decoder_dropout(model, dropout_rate)

    return model


def _inject_decoder_dropout(model: nn.Module, p: float) -> None:
    """
    Walk the U-Net decoder and inject a Dropout2d layer after each
    Conv-BN-ReLU block to reduce overfitting on the small Sen1Floods11 dataset.
    """
    decoder = model.decoder
    for name, child in decoder.named_children():
        # SMP decoder blocks contain a 'block' attribute with conv layers
        if hasattr(child, "block"):
            child.block = nn.Sequential(child.block, nn.Dropout2d(p=p))


# ---------------------------------------------------------------------------
# LOSS FUNCTION
# ---------------------------------------------------------------------------

class DiceBCELoss(nn.Module):
    """
    Combined Dice + Binary Cross-Entropy loss.

    DiceLoss handles class imbalance (water is rare in most images).
    BCE provides per-pixel gradient stability.

    Final loss = 0.5 * BCE + 0.5 * Dice
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)

        probs   = torch.sigmoid(logits)
        flat_p  = probs.view(-1)
        flat_t  = targets.view(-1)
        inter   = (flat_p * flat_t).sum()
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (
            flat_p.sum() + flat_t.sum() + self.smooth
        )

        return 0.5 * bce_loss + 0.5 * dice_loss


# ---------------------------------------------------------------------------
# QUICK SANITY CHECK
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = get_device()
    print(f"Device: {device}")

    model = build_unet().to(device)
    dummy = torch.randn(2, 1, 512, 512).to(device)
    out   = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # expect (2, 1, 512, 512)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
