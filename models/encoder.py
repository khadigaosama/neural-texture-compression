"""
Encoder — 4-block convolutional encoder that maps a 256×256×3 texture
to a 16×16×bottleneck_channels latent tensor.

Shape trace (defaults):
    Input:        (B,  3, 256, 256)
    Block 1:      (B, 64, 128, 128)
    Block 2:      (B,128,  64,  64)
    Block 3:      (B,256,  32,  32)
    Block 4:      (B,256,  16,  16)
    1×1 conv:     (B, 32,  16,  16)   ← bottleneck
"""

import torch
import torch.nn as nn


class EncoderBlock(nn.Module):
    """Conv2d(3×3, stride 2) → BatchNorm → ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class Encoder(nn.Module):
    """
    Parameters
    ----------
    in_channels : int
        Number of input channels (3 for RGB).
    bottleneck_channels : int
        Depth of the bottleneck tensor (default 32).
    use_vae : bool
        If True, output *two* tensors (mu, log_var) instead of one.
    vae_latent_channels : int
        Channel depth for each of mu and log_var (default 16).
    """

    def __init__(
        self,
        in_channels: int = 3,
        bottleneck_channels: int = 32,
        use_vae: bool = False,
        vae_latent_channels: int = 16,
    ):
        super().__init__()
        self.use_vae = use_vae

        # 4 downsampling blocks: 3→64→128→256→256
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(in_channels, 64),
                EncoderBlock(64, 128),
                EncoderBlock(128, 256),
                EncoderBlock(256, 256),
            ]
        )

        if use_vae:
            # Separate 1×1 convs for mu and log_var
            self.conv_mu = nn.Conv2d(256, vae_latent_channels, kernel_size=1)
            self.conv_logvar = nn.Conv2d(256, vae_latent_channels, kernel_size=1)
        else:
            # Single 1×1 conv to reduce to bottleneck depth
            self.bottleneck_conv = nn.Conv2d(
                256, bottleneck_channels, kernel_size=1
            )

    def forward(self, x: torch.Tensor):
        """
        Returns
        -------
        If use_vae=False:
            z : Tensor (B, bottleneck_channels, 16, 16)
            skip_features : list[Tensor]  (one per encoder block, before downsampling)
        If use_vae=True:
            mu, log_var : Tensor, Tensor  each (B, vae_latent_channels, 16, 16)
            skip_features : list[Tensor]
        """
        skip_features = []
        h = x
        for blk in self.blocks:
            skip_features.append(h)  # feature *before* this block
            h = blk(h)

        if self.use_vae:
            mu = self.conv_mu(h)
            log_var = self.conv_logvar(h)
            return mu, log_var, skip_features
        else:
            z = self.bottleneck_conv(h)
            return z, skip_features
