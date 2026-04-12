"""
run_train.py — Main entry-point for training the neural texture compressor.

Usage:
    python run_train.py                        # use defaults from config
    python run_train.py --max-epochs 50        # override epochs
    python run_train.py --use-vae --use-skip   # enable VAE + skip connections
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.config import (
    BOTTLENECK_CHANNELS,
    USE_VAE,
    VAE_LATENT_CHANNELS,
    USE_SKIP_CONNECTIONS,
    USE_ATTENTION,
    LAMBDA_MSE,
    LAMBDA_PERCEPTUAL,
    LAMBDA_SSIM,
    LAMBDA_KL,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MAX_EPOCHS,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    EARLY_STOP_PATIENCE,
    LOG_INTERVAL_EPOCHS,
    DEVICE,
    CHECKPOINT_DIR,
    TENSORBOARD_DIR,
    DATA_PROCESSED_DIR,
    IMAGE_SIZE,
)
from models.autoencoder import TextureAutoencoder
from data.dataset import get_dataloaders
from training.train import run_training


def main():
    parser = argparse.ArgumentParser(
        description="Train the Neural Texture Compressor"
    )
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--bottleneck-channels", type=int, default=BOTTLENECK_CHANNELS)
    parser.add_argument("--use-vae", action="store_true", default=USE_VAE)
    parser.add_argument("--use-skip", action="store_true", default=USE_SKIP_CONNECTIONS)
    parser.add_argument("--use-attention", action="store_true", default=USE_ATTENTION)
    parser.add_argument("--data-dir", type=str, default=DATA_PROCESSED_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print("  Neural Texture Compression — Training")
    print("=" * 60)
    print(f"  Device         : {DEVICE}")
    print(f"  Image size     : {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"  Bottleneck     : 16×16×{args.bottleneck_channels}")
    print(f"  VAE            : {args.use_vae}")
    print(f"  Skip conns     : {args.use_skip}")
    print(f"  Attention      : {args.use_attention}")
    print(f"  Batch size     : {args.batch_size}")
    print(f"  Max epochs     : {args.max_epochs}")
    print(f"  LR             : {args.lr}")
    print(f"  Data dir       : {args.data_dir}")
    print("=" * 60)

    # ── Data ──
    train_loader, val_loader, _ = get_dataloaders(
        root_dir=args.data_dir,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        num_workers=4,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ── Model ──
    model = TextureAutoencoder(
        bottleneck_channels=args.bottleneck_channels,
        use_vae=args.use_vae,
        vae_latent_channels=VAE_LATENT_CHANNELS,
        use_skip=args.use_skip,
        use_attention=args.use_attention,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")

    # ── Train ──
    run_training(
        model,
        train_loader,
        val_loader,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
        scheduler_patience=SCHEDULER_PATIENCE,
        scheduler_factor=SCHEDULER_FACTOR,
        early_stop_patience=EARLY_STOP_PATIENCE,
        log_interval=LOG_INTERVAL_EPOCHS,
        checkpoint_dir=CHECKPOINT_DIR,
        tensorboard_dir=TENSORBOARD_DIR,
        device=DEVICE,
        use_vae=args.use_vae,
        lambda_mse=LAMBDA_MSE,
        lambda_perceptual=LAMBDA_PERCEPTUAL,
        lambda_ssim=LAMBDA_SSIM,
        lambda_kl=LAMBDA_KL,
    )


if __name__ == "__main__":
    main()
