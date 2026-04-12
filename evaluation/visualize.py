"""
Visualize — side-by-side comparison plots of Original | Neural | JPEG.

Usage:
    python evaluation/visualize.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import io
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.autoencoder import TextureAutoencoder
from data.dataset import get_dataloaders
from evaluation.metrics import compute_psnr, compute_ssim
from training.config import (
    BOTTLENECK_CHANNELS,
    USE_VAE,
    VAE_LATENT_CHANNELS,
    USE_SKIP_CONNECTIONS,
    USE_ATTENTION,
    DEVICE,
    IMAGE_SIZE,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DATA_PROCESSED_DIR,
    PROJECT_ROOT,
)


def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) tensor → (H, W, C) uint8 numpy array."""
    return (t.cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)


def _jpeg_at_ratio(tensor: torch.Tensor, target_ratio: float) -> torch.Tensor:
    """JPEG compress/decompress at approximately *target_ratio*."""
    img_uint8 = _tensor_to_np(tensor)
    pil = Image.fromarray(img_uint8)
    orig_bytes = img_uint8.nbytes

    lo, hi = 1, 95
    best_buf = None
    best_diff = float("inf")
    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=mid)
        ratio = orig_bytes / buf.tell()
        diff = abs(ratio - target_ratio)
        if diff < best_diff:
            best_diff = diff
            best_buf = buf
        if ratio < target_ratio:
            hi = mid - 1
        else:
            lo = mid + 1

    best_buf.seek(0)
    recon = np.array(Image.open(best_buf).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(recon.transpose(2, 0, 1))


@torch.no_grad()
def generate_comparisons(
    checkpoint_path: str,
    output_dir: str | None = None,
    device: torch.device = DEVICE,
    n_samples: int = 8,
):
    """
    Create and save side-by-side comparison figures.
    """
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "outputs", "comparisons")
    os.makedirs(output_dir, exist_ok=True)

    # ── Load model ──
    model = TextureAutoencoder(
        bottleneck_channels=BOTTLENECK_CHANNELS,
        use_vae=USE_VAE,
        vae_latent_channels=VAE_LATENT_CHANNELS,
        use_skip=USE_SKIP_CONNECTIONS,
        use_attention=USE_ATTENTION,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ── Load test data ──
    _, _, test_loader = get_dataloaders(
        root_dir=DATA_PROCESSED_DIR,
        image_size=IMAGE_SIZE,
        batch_size=1,
        num_workers=0,
    )

    count = 0
    for batch in test_loader:
        if count >= n_samples:
            break

        img = batch[0]  # (3, H, W)
        img_dev = img.unsqueeze(0).to(device)

        # Neural reconstruction
        recon_neural = model(img_dev)[0].cpu()
        z = model.encode(img_dev)
        c_ratio = np.prod(img.shape) / np.prod(z.shape)

        # JPEG at matched ratio
        recon_jpeg = _jpeg_at_ratio(img, target_ratio=c_ratio)

        # Metrics
        n_psnr = compute_psnr(recon_neural.unsqueeze(0), img.unsqueeze(0))
        n_ssim = compute_ssim(recon_neural.unsqueeze(0), img.unsqueeze(0))
        j_psnr = compute_psnr(recon_jpeg.unsqueeze(0), img.unsqueeze(0))
        j_ssim = compute_ssim(recon_jpeg.unsqueeze(0), img.unsqueeze(0))

        # ── Plot ──
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax in axes:
            ax.axis("off")

        axes[0].imshow(_tensor_to_np(img))
        axes[0].set_title("Original", fontsize=14, fontweight="bold")

        axes[1].imshow(_tensor_to_np(recon_neural))
        axes[1].set_title(
            f"Neural ({c_ratio:.0f}×)\n"
            f"PSNR {n_psnr:.1f} dB | SSIM {n_ssim:.3f}",
            fontsize=12,
        )

        axes[2].imshow(_tensor_to_np(recon_jpeg))
        axes[2].set_title(
            f"JPEG (~{c_ratio:.0f}×)\n"
            f"PSNR {j_psnr:.1f} dB | SSIM {j_ssim:.3f}",
            fontsize=12,
        )

        plt.tight_layout()
        out_path = os.path.join(output_dir, f"comparison_{count:03d}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")
        count += 1

    print(f"\n{count} comparison figures saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate visual comparisons")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(CHECKPOINT_DIR, "best_model.pt"),
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=8)
    args = parser.parse_args()

    generate_comparisons(args.checkpoint, args.output_dir, DEVICE, args.n_samples)
