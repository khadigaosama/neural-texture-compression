"""
Training loop for the Neural Texture Compression autoencoder.

Features:
    • Adam optimizer + ReduceLROnPlateau scheduler
    • TensorBoard logging (losses, PSNR, SSIM, sample reconstructions)
    • Best-model checkpointing (by validation loss)
    • Early stopping
    • VAE KL-divergence support
"""

import os
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from models.autoencoder import TextureAutoencoder
from losses.combined_loss import CombinedLoss


def _compute_psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    """Quick batch-mean PSNR (dB) for monitoring."""
    mse = torch.mean((recon - target) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


def train_one_epoch(
    model: TextureAutoencoder,
    loader: DataLoader,
    criterion: CombinedLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_vae: bool = False,
) -> dict[str, float]:
    """Run one training epoch. Returns averaged loss components."""
    model.train()
    accum = {}
    count = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        recon = model(batch)
        kl = model.kl_divergence() if use_vae else None
        loss, comps = criterion(recon, batch, kl)

        loss.backward()
        optimizer.step()

        for k, v in comps.items():
            accum[k] = accum.get(k, 0.0) + v
        count += 1

    return {k: v / count for k, v in accum.items()}


@torch.no_grad()
def validate(
    model: TextureAutoencoder,
    loader: DataLoader,
    criterion: CombinedLoss,
    device: torch.device,
    use_vae: bool = False,
) -> dict[str, float]:
    """Run one validation pass. Returns averaged loss components + PSNR."""
    model.eval()
    accum = {}
    psnr_sum = 0.0
    count = 0

    for batch in loader:
        batch = batch.to(device)
        recon = model(batch)
        kl = model.kl_divergence() if use_vae else None
        _, comps = criterion(recon, batch, kl)
        psnr_sum += _compute_psnr(recon, batch)

        for k, v in comps.items():
            accum[k] = accum.get(k, 0.0) + v
        count += 1

    avg = {k: v / count for k, v in accum.items()}
    avg["psnr"] = psnr_sum / count
    return avg


@torch.no_grad()
def _log_reconstructions(
    model: TextureAutoencoder,
    fixed_batch: torch.Tensor,
    writer: SummaryWriter,
    epoch: int,
    device: torch.device,
):
    """Log a grid of [original | reconstruction] pairs."""
    model.eval()
    recon = model(fixed_batch.to(device)).cpu()
    originals = fixed_batch[:8]
    reconstructed = recon[:8]

    grid = make_grid(
        torch.cat([originals, reconstructed], dim=0),
        nrow=8,
        normalize=False,
        padding=2,
    )
    writer.add_image("Reconstructions/top=orig_bottom=recon", grid, epoch)


def run_training(
    model: TextureAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    max_epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    scheduler_patience: int = 5,
    scheduler_factor: float = 0.5,
    early_stop_patience: int = 15,
    log_interval: int = 10,
    checkpoint_dir: str = "checkpoints",
    tensorboard_dir: str = "runs",
    device: torch.device = torch.device("cpu"),
    use_vae: bool = False,
    lambda_mse: float = 1.0,
    lambda_perceptual: float = 0.1,
    lambda_ssim: float = 0.5,
    lambda_kl: float = 0.0001,
):
    """
    Full training procedure.

    Returns the path to the best checkpoint.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = model.to(device)
    criterion = CombinedLoss(
        lambda_mse=lambda_mse,
        lambda_perceptual=lambda_perceptual,
        lambda_ssim=lambda_ssim,
        lambda_kl=lambda_kl,
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=scheduler_patience,
        factor=scheduler_factor,
    )

    writer = SummaryWriter(log_dir=tensorboard_dir)

    # Grab a fixed mini-batch for visual logging
    fixed_batch = next(iter(val_loader))[:8]

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")

    print(f"Training on {device} | VAE={use_vae} | Max epochs={max_epochs}")
    print("-" * 60)

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()

        # --- Train ---
        train_stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_vae,
        )

        # --- Validate ---
        val_stats = validate(model, val_loader, criterion, device, use_vae)

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        # --- Scheduler step ---
        scheduler.step(val_stats["total"])

        # --- TensorBoard ---
        for k, v in train_stats.items():
            writer.add_scalar(f"Train/{k}", v, epoch)
        for k, v in val_stats.items():
            writer.add_scalar(f"Val/{k}", v, epoch)
        writer.add_scalar("LR", lr_now, epoch)

        if epoch % log_interval == 0 or epoch == 1:
            _log_reconstructions(model, fixed_batch, writer, epoch, device)

        # --- Print ---
        print(
            f"Epoch {epoch:3d}/{max_epochs} | "
            f"train_loss={train_stats['total']:.4f} | "
            f"val_loss={val_stats['total']:.4f} | "
            f"val_psnr={val_stats['psnr']:.2f} dB | "
            f"val_ssim={val_stats.get('ssim', 0):.4f} | "
            f"lr={lr_now:.2e} | "
            f"{elapsed:.1f}s"
        )

        # --- Checkpoint best ---
        if val_stats["total"] < best_val_loss:
            best_val_loss = val_stats["total"]
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_psnr": val_stats["psnr"],
                    "val_ssim": val_stats.get("ssim", 0),
                },
                best_ckpt_path,
            )
            print(f"  ✓ Saved best model (val_loss={best_val_loss:.4f})")
        else:
            epochs_no_improve += 1

        # --- Early stopping ---
        if epochs_no_improve >= early_stop_patience:
            print(
                f"\nEarly stopping at epoch {epoch} "
                f"(no improvement for {early_stop_patience} epochs)."
            )
            break

    writer.close()
    print(f"\nTraining complete. Best checkpoint: {best_ckpt_path}")
    return best_ckpt_path
