"""
Evaluation metrics for the Neural Texture Compression project.

Functions:
    • compute_psnr       — Peak Signal-to-Noise Ratio (dB)
    • compute_ssim       — Structural Similarity Index
    • compute_compression_ratio — original / compressed size
    • measure_decode_time — GPU-timed decoder latency
"""

import time

import torch
import numpy as np
from pytorch_msssim import ssim as _ssim_fn


# ─────────────────────── PSNR ──────────────────────────────────
def compute_psnr(
    recon: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0,
) -> float:
    """
    PSNR in dB between two batches of images.

    Parameters
    ----------
    recon, target : (B, C, H, W) tensors in [0, max_val]
    max_val : the maximum pixel value (1.0 for normalised images)

    Returns
    -------
    Mean PSNR (dB) across the batch.
    """
    mse = torch.mean((recon - target) ** 2, dim=[1, 2, 3])  # per-image
    psnr = 10.0 * torch.log10(max_val**2 / (mse + 1e-10))
    return psnr.mean().item()


# ─────────────────────── SSIM ──────────────────────────────────
def compute_ssim(
    recon: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """
    Mean SSIM across a batch.

    Returns a scalar float in [0, 1].
    """
    return _ssim_fn(recon, target, data_range=data_range, size_average=True).item()


# ─────────────────── Compression ratio ─────────────────────────
def compute_compression_ratio(
    original_shape: tuple[int, ...],
    bottleneck_shape: tuple[int, ...],
    dtype_bytes: int = 4,
) -> float:
    """
    Ratio = original_size / compressed_size.

    Both sizes are computed from the tensor shapes,
    assuming float32 (4 bytes per element) by default.
    """
    orig_elems = 1
    for s in original_shape:
        orig_elems *= s

    comp_elems = 1
    for s in bottleneck_shape:
        comp_elems *= s

    return (orig_elems * dtype_bytes) / (comp_elems * dtype_bytes)


# ─────────────────── Decode time ───────────────────────────────
def measure_decode_time(
    model,
    bottleneck_tensor: torch.Tensor,
    device: torch.device,
    n_runs: int = 100,
    warmup: int = 10,
) -> dict[str, float]:
    """
    Measure decoder inference time.

    Returns dict with keys 'mean_ms' and 'std_ms'.
    Uses CUDA events for accurate GPU timing when available.
    """
    model.eval()
    z = bottleneck_tensor.to(device)

    use_cuda = device.type == "cuda"

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model.decode(z)

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if use_cuda:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model.decode(z)
                end_event.record()
                torch.cuda.synchronize()
                times.append(start_event.elapsed_time(end_event))
            else:
                t0 = time.perf_counter()
                _ = model.decode(z)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)

    arr = np.array(times)
    return {"mean_ms": float(arr.mean()), "std_ms": float(arr.std())}


# ─────────────────── Evaluate full test set ────────────────────
@torch.no_grad()
def evaluate_test_set(model, test_loader, device) -> dict[str, float]:
    """
    Run the model over the full test set and return aggregated metrics.
    """
    model.eval()
    all_psnr = []
    all_ssim = []

    for batch in test_loader:
        batch = batch.to(device)
        recon = model(batch)
        all_psnr.append(compute_psnr(recon, batch))
        all_ssim.append(compute_ssim(recon, batch))

    return {
        "psnr_mean": float(np.mean(all_psnr)),
        "psnr_std": float(np.std(all_psnr)),
        "ssim_mean": float(np.mean(all_ssim)),
        "ssim_std": float(np.std(all_ssim)),
    }
