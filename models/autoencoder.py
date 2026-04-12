"""
TextureAutoencoder — wraps Encoder + Decoder into a single nn.Module.

Supports two operating modes:
    • AE mode  (default)  — deterministic bottleneck
    • VAE mode            — reparameterized Gaussian bottleneck with KL loss
"""

import torch
import torch.nn as nn

from models.encoder import Encoder
from models.decoder import Decoder


class TextureAutoencoder(nn.Module):
    """
    Parameters
    ----------
    bottleneck_channels : int
        Channel depth of the latent representation (AE mode).
    use_vae : bool
        Enable variational bottleneck. When True the encoder outputs
        mu and log_var and we sample z via the reparameterization trick.
    vae_latent_channels : int
        Channel depth for mu / log_var (VAE mode).
    use_skip : bool
        Forward encoder features to the decoder (U-Net-style).
    use_attention : bool
        Attach attention gates at each decoder stage (requires skips).
    """

    def __init__(
        self,
        bottleneck_channels: int = 32,
        use_vae: bool = False,
        vae_latent_channels: int = 16,
        use_skip: bool = False,
        use_attention: bool = False,
    ):
        super().__init__()
        self.use_vae = use_vae
        self.use_skip = use_skip

        # Encoder ----------------------------------------------------------
        self.encoder = Encoder(
            in_channels=3,
            bottleneck_channels=bottleneck_channels,
            use_vae=use_vae,
            vae_latent_channels=vae_latent_channels,
        )

        # Decoder ----------------------------------------------------------
        dec_in_ch = vae_latent_channels if use_vae else bottleneck_channels
        self.decoder = Decoder(
            bottleneck_channels=dec_in_ch,
            out_channels=3,
            use_skip=use_skip,
            use_attention=use_attention,
        )

        # VAE bookkeeping --------------------------------------------------
        self._mu: torch.Tensor | None = None
        self._log_var: torch.Tensor | None = None

    # ----- reparameterization trick ----------------------------------------
    @staticmethod
    def _reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ----- KL divergence ---------------------------------------------------
    def kl_divergence(self) -> torch.Tensor:
        """KL(q(z|x) || p(z)) assuming p = N(0, I)."""
        if self._mu is None or self._log_var is None:
            return torch.tensor(0.0)
        return -0.5 * torch.sum(
            1 + self._log_var - self._mu.pow(2) - self._log_var.exp()
        )

    # ----- forward ---------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_vae:
            mu, log_var, skips = self.encoder(x)
            self._mu = mu
            self._log_var = log_var
            z = self._reparameterize(mu, log_var)
        else:
            z, skips = self.encoder(x)

        recon = self.decoder(z, skips if self.use_skip else None)
        return recon

    # ----- encode / decode separately (useful for evaluation) ---------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the bottleneck tensor (no gradient needed)."""
        with torch.no_grad():
            if self.use_vae:
                mu, _, _ = self.encoder(x)
                return mu  # use the mean for deterministic encoding
            else:
                z, _ = self.encoder(x)
                return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a bottleneck tensor back to an image."""
        with torch.no_grad():
            return self.decoder(z)
