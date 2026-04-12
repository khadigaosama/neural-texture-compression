"""
run_eval.py — Main entry-point for evaluation and benchmarking.

Usage:
    python run_eval.py                                      # defaults
    python run_eval.py --checkpoint checkpoints/best_model.pt --visualize
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.config import CHECKPOINT_DIR, DEVICE
from evaluation.benchmark import run_benchmark
from evaluation.visualize import generate_comparisons


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the Neural Texture Compressor"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(CHECKPOINT_DIR, "best_model.pt"),
    )
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--target-ratio", type=float, default=20.0)
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Also generate side-by-side comparison images.",
    )
    parser.add_argument("--n-vis", type=int, default=8, help="Number of visual samples")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("  Neural Texture Compression — Evaluation")
    print("=" * 60)

    if not os.path.isfile(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        print("Train a model first with: python run_train.py")
        sys.exit(1)

    # ── Benchmark ──
    results = run_benchmark(
        args.checkpoint,
        device=DEVICE,
        target_ratio=args.target_ratio,
        max_samples=args.max_samples,
    )

    # ── Visual comparisons ──
    if args.visualize:
        generate_comparisons(
            args.checkpoint,
            output_dir=args.output_dir,
            device=DEVICE,
            n_samples=args.n_vis,
        )


if __name__ == "__main__":
    main()
