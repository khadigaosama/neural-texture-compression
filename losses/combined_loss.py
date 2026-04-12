"""
CombinedLoss — weighted sum of:
    1. MSE           (pixel reconstruction)
    2. Perceptual    (VGG-16 feature matching)
    3. SSIM          (structural similarity)
    4. KL divergence (VAE regularisation — optional)

Total = λ₁·MSE + λ₂·Perceptual + λ₃·(1 - SSIM) [+ λ₄·KL]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_msssim import ssim as compute_ssim

from models.vgg_perceptual import VGGPerceptualNet


class CombinedLoss(nn.Module):
    """
    Parameters
    ----------
    lambda_mse : float
        Weight for the MSE term.
    lambda_perceptual : float
        Weight for the perceptual (VGG) term.
    lambda_ssim : float
        Weight for the SSIM term.
    lambda_kl : float
        Weight for the KL-divergence term (only active when kl is passed).
    device : torch.device
        Where to put the VGG feature extractor.
    """

    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_perceptual: float = 0.1,
        lambda_ssim: float = 0.5,
        lambda_kl: float = 0.0001,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ssim = lambda_ssim
        self.lambda_kl = lambda_kl

        # Frozen VGG feature extractor (lives on the same device as the model)
        self.vgg = VGGPerceptualNet().to(device).eval()

    # ------------------------------------------------------------------
    def forward(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        kl: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Parameters
        ----------
        recon  : (B, 3, H, W) reconstructed image in [0, 1]
        target : (B, 3, H, W) ground-truth image in [0, 1]
        kl     : scalar tensor — KL divergence from the VAE (optional)

        Returns
        -------
        total_loss : scalar tensor (for .backward())
        components : dict with individual loss values (for logging)
        """

        # 1) MSE
        mse = F.mse_loss(recon, target)

        # 2) Perceptual — recon must keep gradients; target is detached
        feat_recon = self.vgg(recon)
        with torch.no_grad():
            feat_target = self.vgg(target)
        perceptual = F.mse_loss(feat_recon, feat_target)

        # 3) SSIM  (compute_ssim returns similarity in [0, 1]; we want loss)
        ssim_val = compute_ssim(recon, target, data_range=1.0, size_average=True)
        ssim_loss = 1.0 - ssim_val

        # 4) KL (optional)
        kl_loss = kl if kl is not None else torch.tensor(0.0, device=recon.device)

        # Weighted sum
        total = (
            self.lambda_mse * mse
            + self.lambda_perceptual * perceptual
            + self.lambda_ssim * ssim_loss
            + self.lambda_kl * kl_loss
        )

        components = {
            "mse": mse.item(),
            "perceptual": perceptual.item(),
            "ssim": ssim_val.item(),
            "ssim_loss": ssim_loss.item(),
            "kl": kl_loss.item() if isinstance(kl_loss, torch.Tensor) else 0.0,
            "total": total.item(),
        }

        return total, components
