"""
Benchmark — compare the neural compressor against JPEG and PNG baselines
at matched compression ratios on the test set.

Usage:
    python evaluation/benchmark.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image
from tabulate import tabulate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.autoencoder import TextureAutoencoder
from data.dataset import get_dataloaders
from evaluation.metrics import compute_psnr, compute_ssim, measure_decode_time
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
)


# ─────────────────── JPEG baseline ─────────────────────────────
def _jpeg_round_trip(
    tensor: torch.Tensor, target_ratio: float
) -> tuple[torch.Tensor, float]:
    """
    Compress & decompress a (C, H, W) tensor with JPEG at approximately
    *target_ratio*.  Returns the reconstructed tensor and actual ratio.
    """
    img_uint8 = (tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8)
    orig_bytes = img_uint8.nbytes

    # Binary-search for quality that gives the target ratio
    lo, hi = 1, 95
    best_buf = None
    best_ratio = 0.0
    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=mid)
        compressed_bytes = buf.tell()
        ratio = orig_bytes / compressed_bytes
        if ratio < target_ratio:
            hi = mid - 1
        else:
            lo = mid + 1
        if best_buf is None or abs(ratio - target_ratio) < abs(
            best_ratio - target_ratio
        ):
            best_buf = buf
            best_ratio = ratio

    best_buf.seek(0)
    recon_pil = Image.open(best_buf).convert("RGB")
    recon_arr = np.array(recon_pil).astype(np.float32) / 255.0
    recon_tensor = torch.from_numpy(recon_arr.transpose(2, 0, 1))
    return recon_tensor, best_ratio


def _png_round_trip(tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    """PNG is lossless — returns the same image and the actual ratio."""
    img_uint8 = (tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8)
    orig_bytes = img_uint8.nbytes

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    compressed_bytes = buf.tell()
    ratio = orig_bytes / compressed_bytes

    return tensor.clone(), ratio


# ─────────────────── main benchmark ────────────────────────────
@torch.no_grad()
def run_benchmark(
    checkpoint_path: str,
    device: torch.device = DEVICE,
    target_ratio: float = 20.0,
    max_samples: int = 200,
):
    """
    Load model, run test set through neural / JPEG / PNG, print comparison.
    """
    # ---- model ----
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

    # ---- data ----
    _, _, test_loader = get_dataloaders(
        root_dir=DATA_PROCESSED_DIR,
        image_size=IMAGE_SIZE,
        batch_size=1,
        num_workers=0,
    )

    # Accumulators
    neural_psnr, neural_ssim = [], []
    jpeg_psnr, jpeg_ssim = [], []
    jpeg_ratios = []
    png_ratios = []
    neural_ratios = []

    count = 0
    for batch in test_loader:
        if count >= max_samples:
            break
        img = batch[0]  # (3, H, W)
        img_dev = img.unsqueeze(0).to(device)

        # --- Neural ---
        recon_neural = model(img_dev)
        z = model.encode(img_dev)
        c_ratio = np.prod(img.shape) / np.prod(z.shape)
        neural_ratios.append(c_ratio)
        neural_psnr.append(compute_psnr(recon_neural, img_dev))
        neural_ssim.append(compute_ssim(recon_neural, img_dev))

        # --- JPEG at matched ratio ---
        recon_jpg, jr = _jpeg_round_trip(img, target_ratio=c_ratio)
        jpeg_ratios.append(jr)
        jpeg_psnr.append(
            compute_psnr(recon_jpg.unsqueeze(0), img.unsqueeze(0))
        )
        jpeg_ssim.append(
            compute_ssim(recon_jpg.unsqueeze(0), img.unsqueeze(0))
        )

        # --- PNG ---
        _, pr = _png_round_trip(img)
        png_ratios.append(pr)

        count += 1

    # --- Decode time ---
    dummy_z = torch.randn(1, z.shape[1], z.shape[2], z.shape[3]).to(device)
    timing = measure_decode_time(model, dummy_z, device, n_runs=50)

    # --- Summary table ---
    rows = [
        [
            "Neural (ours)",
            f"{np.mean(neural_psnr):.2f} ± {np.std(neural_psnr):.2f}",
            f"{np.mean(neural_ssim):.4f} ± {np.std(neural_ssim):.4f}",
            f"{np.mean(neural_ratios):.1f}×",
            f"{timing['mean_ms']:.2f} ± {timing['std_ms']:.2f} ms",
        ],
        [
            "JPEG (matched)",
            f"{np.mean(jpeg_psnr):.2f} ± {np.std(jpeg_psnr):.2f}",
            f"{np.mean(jpeg_ssim):.4f} ± {np.std(jpeg_ssim):.4f}",
            f"{np.mean(jpeg_ratios):.1f}×",
            "—",
        ],
        [
            "PNG (lossless)",
            "∞",
            "1.0000",
            f"{np.mean(png_ratios):.1f}×",
            "—",
        ],
    ]
    headers = ["Method", "PSNR (dB)", "SSIM", "Ratio", "Decode time"]
    print("\n" + tabulate(rows, headers=headers, tablefmt="github"))
    print(f"\nEvaluated on {count} test textures.\n")

    return {
        "neural": {
            "psnr": float(np.mean(neural_psnr)),
            "ssim": float(np.mean(neural_ssim)),
            "ratio": float(np.mean(neural_ratios)),
        },
        "jpeg": {
            "psnr": float(np.mean(jpeg_psnr)),
            "ssim": float(np.mean(jpeg_ssim)),
            "ratio": float(np.mean(jpeg_ratios)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark neural vs baselines")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(CHECKPOINT_DIR, "best_model.pt"),
    )
    parser.add_argument("--target-ratio", type=float, default=20.0)
    parser.add_argument("--max-samples", type=int, default=200)
    args = parser.parse_args()

    run_benchmark(args.checkpoint, DEVICE, args.target_ratio, args.max_samples)
