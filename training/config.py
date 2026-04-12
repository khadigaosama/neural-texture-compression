"""
Central configuration for the Neural Texture Compression project.
All hyperparameters, paths, and device settings live here.
"""

import os
import torch

# ──────────────────────────── Paths ────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
TENSORBOARD_DIR = os.path.join(PROJECT_ROOT, "runs")

# ──────────────────────────── Data ─────────────────────────────
IMAGE_SIZE = 256                # H = W for square patches
CHANNELS = 3                   # RGB
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# ──────────────────────────── Augmentation ─────────────────────
AUGMENT_FLIP_P = 0.5           # probability for H/V flips
AUGMENT_BRIGHTNESS = 0.1       # ±10 %
AUGMENT_CONTRAST = 0.1         # ±10 %

# ──────────────────────────── Model ────────────────────────────
BOTTLENECK_CHANNELS = 32       # latent depth  → 16×16×32
USE_SKIP_CONNECTIONS = False   # U-Net-style skips
USE_VAE = False                # probabilistic bottleneck
USE_ATTENTION = False          # attention gates in decoder
VAE_LATENT_CHANNELS = 16       # channels for mu / log_var each

# ──────────────────────────── Loss ─────────────────────────────
LAMBDA_MSE = 1.0               # λ₁  — reconstruction
LAMBDA_PERCEPTUAL = 0.1        # λ₂  — VGG feature matching
LAMBDA_SSIM = 0.5              # λ₃  — structural similarity
LAMBDA_KL = 0.0001             # λ₄  — KL divergence (VAE only)

# ──────────────────────────── Training ─────────────────────────
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 100
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
EARLY_STOP_PATIENCE = 15
LOG_INTERVAL_EPOCHS = 10       # save sample reconstructions every N epochs

# ──────────────────────────── Device ───────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
