"""
Decoder — mirror of the Encoder.  Uses ConvTranspose2d blocks to
upsample the bottleneck tensor back to full resolution.

Optional features:
    • Skip connections (U-Net style) — concat encoder features
    • Spatial attention gates               — learned soft masks

Shape trace (defaults, no skips):
    Input:        (B, 32, 16,  16)
    Block 1:      (B,256, 32,  32)
    Block 2:      (B,128, 64,  64)
    Block 3:      (B, 64,128, 128)
    Block 4:      (B,  3,256, 256)  ← reconstructed texture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────── Attention Gate ────────────────────
class AttentionGate(nn.Module):
    """
    Additive spatial attention gate.

    Given a gating signal *g* (from the decoder path) and
    a skip feature *x* (from the encoder path or the previous
    decoder block), produce a soft attention mask that highlights
    high-detail spatial regions.
    """

    def __init__(self, g_ch: int, x_ch: int, inter_ch: int):
        super().__init__()
        self.W_g = nn.Conv2d(g_ch, inter_ch, kernel_size=1, bias=False)
        self.W_x = nn.Conv2d(x_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # Align spatial sizes (g may differ from x by a factor of 2)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.relu(g1 + x1))  # (B, 1, H, W)
        return x * alpha


# ──────────────────────────── Decoder Block ────────────────────
class DecoderBlock(nn.Module):
    """ConvTranspose2d(4×4, stride 2) → BatchNorm → ReLU.

    If *use_skip* is True the block expects a skip tensor to be
    concatenated along the channel axis before the transposed conv.

    If *use_attention* is True an AttentionGate is applied to the
    skip tensor first.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        use_skip: bool = False,
        skip_ch: int = 0,
        use_attention: bool = False,
    ):
        super().__init__()
        self.use_skip = use_skip
        self.use_attention = use_attention

        actual_in = in_ch + skip_ch if use_skip else in_ch

        self.up = nn.Sequential(
            nn.ConvTranspose2d(
                actual_in, out_ch, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        if use_attention and use_skip:
            self.attn = AttentionGate(
                g_ch=in_ch, x_ch=skip_ch, inter_ch=skip_ch // 2 or 1
            )

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.use_skip and skip is not None:
            if self.use_attention:
                skip = self.attn(x, skip)
            # Align spatial dims before concat
            if x.shape[2:] != skip.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.up(x)


# ──────────────────────────── Full Decoder ─────────────────────
class Decoder(nn.Module):
    """
    Parameters
    ----------
    bottleneck_channels : int
        Depth of the incoming latent tensor.
    out_channels : int
        Number of output channels (3 for RGB).
    use_skip : bool
        Accept and use skip connections from the encoder.
    use_attention : bool
        Apply attention gates on skip connections.
    """

    def __init__(
        self,
        bottleneck_channels: int = 32,
        out_channels: int = 3,
        use_skip: bool = False,
        use_attention: bool = False,
    ):
        super().__init__()
        self.use_skip = use_skip

        # Channel progression (reverse of encoder): 32→256→128→64→out
        # Skip channels at each stage come from encoder *before* each
        # encoder block, so in reverse order: 256, 128, 64, 3
        skip_chs = [256, 128, 64, 3] if use_skip else [0, 0, 0, 0]

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    bottleneck_channels, 256,
                    use_skip=use_skip, skip_ch=skip_chs[0],
                    use_attention=use_attention,
                ),
                DecoderBlock(
                    256, 128,
                    use_skip=use_skip, skip_ch=skip_chs[1],
                    use_attention=use_attention,
                ),
                DecoderBlock(
                    128, 64,
                    use_skip=use_skip, skip_ch=skip_chs[2],
                    use_attention=use_attention,
                ),
                DecoderBlock(
                    64, 64,
                    use_skip=use_skip, skip_ch=skip_chs[3],
                    use_attention=use_attention,
                ),
            ]
        )

        # Final refinement → RGB with Sigmoid
        self.final = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        z: torch.Tensor,
        skip_features: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z : Tensor (B, bottleneck_channels, 16, 16)
        skip_features : list of 4 Tensors from the encoder (in encoder
            order, i.e. largest spatial first).  Reversed internally.
        """
        h = z
        # Reverse skip list so index 0 aligns with the first decoder block
        skips = list(reversed(skip_features)) if skip_features else [None] * 4

        for blk, sk in zip(self.blocks, skips):
            h = blk(h, sk)

        return self.final(h)
