"""
Generate synthetic procedural textures for training data augmentation.

Patterns generated:
    1. Perlin-like noise (gradient noise via interpolation)
    2. Fractal Brownian motion (layered noise)
    3. Checkerboard
    4. Stripes (horizontal, vertical, diagonal)
    5. Voronoi / Worley cells

Usage:
    python data/generate_procedural.py --num 200 --size 256 --out data/processed/procedural
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image


# ─────────────────── helpers ───────────────────────────────────
def _lerp(a, b, t):
    return a + t * (b - a)


def _fade(t):
    """Quintic fade for smoother interpolation."""
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def _perlin_2d(shape, scale=8, seed=None):
    """Generate a single-channel 2-D Perlin-like noise array in [0, 1]."""
    rng = np.random.default_rng(seed)
    h, w = shape
    # Grid of random gradient angles
    gx = int(np.ceil(w / scale)) + 2
    gy = int(np.ceil(h / scale)) + 2
    angles = rng.uniform(0, 2 * np.pi, (gy, gx))
    grads_x = np.cos(angles)
    grads_y = np.sin(angles)

    out = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            gx0 = x / scale
            gy0 = y / scale
            ix = int(gx0)
            iy = int(gy0)
            fx = gx0 - ix
            fy = gy0 - iy

            u = _fade(fx)
            v = _fade(fy)

            def dot_grad(iy_, ix_, dy, dx):
                return grads_x[iy_, ix_] * dx + grads_y[iy_, ix_] * dy

            n00 = dot_grad(iy, ix, fy, fx)
            n10 = dot_grad(iy + 1, ix, fy - 1, fx)
            n01 = dot_grad(iy, ix + 1, fy, fx - 1)
            n11 = dot_grad(iy + 1, ix + 1, fy - 1, fx - 1)

            nx0 = _lerp(n00, n01, u)
            nx1 = _lerp(n10, n11, u)
            out[y, x] = _lerp(nx0, nx1, v)

    # Normalise to [0, 1]
    out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    return out


def _perlin_fast(shape, scale=8, seed=None):
    """Vectorised Perlin noise — much faster than the loop version."""
    rng = np.random.default_rng(seed)
    h, w = shape
    gx = int(np.ceil(w / scale)) + 2
    gy = int(np.ceil(h / scale)) + 2
    angles = rng.uniform(0, 2 * np.pi, (gy, gx))
    grads_x = np.cos(angles)
    grads_y = np.sin(angles)

    ys = np.arange(h, dtype=np.float32) / scale
    xs = np.arange(w, dtype=np.float32) / scale
    xs_grid, ys_grid = np.meshgrid(xs, ys)

    ix = xs_grid.astype(int)
    iy = ys_grid.astype(int)
    fx = xs_grid - ix
    fy = ys_grid - iy

    u = _fade(fx)
    v = _fade(fy)

    n00 = grads_x[iy, ix] * fx + grads_y[iy, ix] * fy
    n10 = grads_x[iy + 1, ix] * fx + grads_y[iy + 1, ix] * (fy - 1)
    n01 = grads_x[iy, ix + 1] * (fx - 1) + grads_y[iy, ix + 1] * fy
    n11 = grads_x[iy + 1, ix + 1] * (fx - 1) + grads_y[iy + 1, ix + 1] * (fy - 1)

    nx0 = _lerp(n00, n01, u)
    nx1 = _lerp(n10, n11, u)
    out = _lerp(nx0, nx1, v)
    out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    return out.astype(np.float32)


# ─────────────────── pattern generators ────────────────────────
def gen_perlin(size, rng):
    """3-channel Perlin noise (each channel has a different seed/scale)."""
    channels = []
    for _ in range(3):
        scale = rng.integers(4, 32)
        c = _perlin_fast((size, size), scale=int(scale), seed=int(rng.integers(0, 2**31)))
        channels.append(c)
    return np.stack(channels, axis=-1)


def gen_fbm(size, rng, octaves=5):
    """Fractal Brownian motion — layered Perlin noise."""
    channels = []
    for _ in range(3):
        total = np.zeros((size, size), dtype=np.float32)
        amplitude = 1.0
        base_scale = rng.integers(4, 16)
        for o in range(octaves):
            scale = max(2, int(base_scale / (2**o)))
            total += amplitude * _perlin_fast(
                (size, size), scale=scale, seed=int(rng.integers(0, 2**31))
            )
            amplitude *= 0.5
        total = (total - total.min()) / (total.max() - total.min() + 1e-8)
        channels.append(total)
    return np.stack(channels, axis=-1)


def gen_checkerboard(size, rng):
    """Colored checkerboard pattern."""
    n = int(rng.integers(4, 32))
    block = size // n
    if block < 1:
        block = 1
    img = np.zeros((size, size, 3), dtype=np.float32)
    c1 = rng.uniform(0, 1, 3).astype(np.float32)
    c2 = rng.uniform(0, 1, 3).astype(np.float32)
    for y in range(size):
        for x in range(size):
            if ((y // block) + (x // block)) % 2 == 0:
                img[y, x] = c1
            else:
                img[y, x] = c2
    return img


def gen_stripes(size, rng):
    """Colored stripes — horizontal, vertical, or diagonal."""
    freq = int(rng.integers(4, 32))
    direction = rng.choice(["h", "v", "d"])
    c1 = rng.uniform(0.0, 1.0, 3).astype(np.float32)
    c2 = rng.uniform(0.0, 1.0, 3).astype(np.float32)

    ys = np.arange(size, dtype=np.float32)
    xs = np.arange(size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    if direction == "h":
        wave = np.sin(2 * np.pi * freq * yy / size)
    elif direction == "v":
        wave = np.sin(2 * np.pi * freq * xx / size)
    else:
        wave = np.sin(2 * np.pi * freq * (xx + yy) / size)

    mask = ((wave > 0).astype(np.float32))[..., None]
    img = mask * c1 + (1 - mask) * c2
    return img.astype(np.float32)


def gen_voronoi(size, rng, n_points=None):
    """Voronoi / Worley cell texture."""
    if n_points is None:
        n_points = int(rng.integers(8, 64))
    points = rng.uniform(0, size, (n_points, 2)).astype(np.float32)
    colors = rng.uniform(0, 1, (n_points, 3)).astype(np.float32)

    ys = np.arange(size, dtype=np.float32)
    xs = np.arange(size, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    img = np.zeros((size, size, 3), dtype=np.float32)
    min_dist = np.full((size, size), np.inf, dtype=np.float32)

    for i in range(n_points):
        d = np.sqrt((xx - points[i, 0]) ** 2 + (yy - points[i, 1]) ** 2)
        mask = d < min_dist
        min_dist[mask] = d[mask]
        img[mask] = colors[i]

    return img


# ─────────────────── main ──────────────────────────────────────
GENERATORS = {
    "perlin": gen_perlin,
    "fbm": gen_fbm,
    "checkerboard": gen_checkerboard,
    "stripes": gen_stripes,
    "voronoi": gen_voronoi,
}


def generate_textures(out_dir: str, num: int = 200, size: int = 256, seed: int = 42):
    """Generate *num* procedural textures and save to *out_dir*."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    patterns = list(GENERATORS.keys())

    for i in range(num):
        pat = patterns[i % len(patterns)]
        img_f = GENERATORS[pat](size, rng)
        img_u8 = (np.clip(img_f, 0, 1) * 255).astype(np.uint8)
        fname = f"{pat}_{i:04d}.png"
        Image.fromarray(img_u8).save(os.path.join(out_dir, fname))

    print(f"Generated {num} procedural textures → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate procedural textures")
    parser.add_argument("--num", type=int, default=200, help="Number of textures")
    parser.add_argument("--size", type=int, default=256, help="Image size (square)")
    parser.add_argument("--out", type=str, default=None, help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if args.out is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args.out = os.path.join(project_root, "data", "processed", "procedural")

    generate_textures(args.out, args.num, args.size, args.seed)
