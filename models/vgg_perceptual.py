"""
VGGPerceptualNet — frozen VGG-16 feature extractor used to compute
perceptual loss (a.k.a. feature-matching loss).

Extracts features up to conv4_3 (layer index 22 in torchvision's
``vgg16.features``).  All parameters are frozen — no gradients flow
back through VGG during training.
"""

import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights


class VGGPerceptualNet(nn.Module):
    """
    Parameters
    ----------
    layer_idx : int
        Index into ``vgg16.features`` to slice up to (exclusive).
        Default 23 captures up to conv4_3 (ReLU included).
    """

    def __init__(self, layer_idx: int = 23):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_idx])

        # Freeze everything — this is a fixed feature extractor
        for param in self.features.parameters():
            param.requires_grad = False

        # ImageNet normalization constants
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize from [0, 1] to ImageNet stats."""
        return (x - self.mean) / self.std

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, 3, H, W) in [0, 1]

        Returns
        -------
        features : Tensor  (B, C, H', W')
        """
        return self.features(self._normalize(x))
