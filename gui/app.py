"""
Neural Texture Compression — Web Dashboard

A Flask-based GUI for compressing, comparing, and evaluating textures.
Run:  python gui/app.py
Open: http://localhost:5000
"""

import base64
import io
import os
import sys
import time

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.autoencoder import TextureAutoencoder
from evaluation.metrics import compute_psnr, compute_ssim
from training.config import (
    BOTTLENECK_CHANNELS,
    USE_VAE,
    VAE_LATENT_CHANNELS,
    USE_SKIP_CONNECTIONS,
    USE_ATTENTION,
    CHECKPOINT_DIR,
    IMAGE_SIZE,
)

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)

# ─────────────────── Global model state ────────────────────────
_state = {
    "model": None,
    "device": torch.device("cpu"),
    "loaded_checkpoint": None,
}


def _load_model(checkpoint_path: str | None = None):
    """Load (or reload) the autoencoder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextureAutoencoder(
        bottleneck_channels=BOTTLENECK_CHANNELS,
        use_vae=USE_VAE,
        vae_latent_channels=VAE_LATENT_CHANNELS,
        use_skip=USE_SKIP_CONNECTIONS,
        use_attention=USE_ATTENTION,
    ).to(device)

    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        _state["loaded_checkpoint"] = checkpoint_path
    else:
        _state["loaded_checkpoint"] = None

    model.eval()
    _state["model"] = model
    _state["device"] = device
    return model


def _tensor_to_b64(t: torch.Tensor) -> str:
    """(C, H, W) tensor [0,1] → base64 PNG string."""
    arr = (t.cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _pil_to_tensor(pil_img: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
    """PIL Image → (1, 3, H, W) float tensor in [0, 1] + original (W, H)."""
    rgb = pil_img.convert("RGB")
    orig_size = rgb.size  # (W, H) before resize
    rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(rgb).astype(np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0), orig_size


def _jpeg_compress(tensor: torch.Tensor, quality: int = 15) -> tuple[str, float]:
    """JPEG round-trip, returns base64 string and file size in KB."""
    arr = (tensor.cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    size_kb = buf.tell() / 1024
    buf.seek(0)
    recon = Image.open(buf).convert("RGB")
    recon_arr = np.array(recon).astype(np.float32) / 255.0
    recon_t = torch.from_numpy(recon_arr.transpose(2, 0, 1))
    return _tensor_to_b64(recon_t), size_kb, recon_t


# ─────────────────── Routes ────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    return jsonify({
        "model_loaded": _state["model"] is not None,
        "checkpoint": _state["loaded_checkpoint"],
        "checkpoint_exists": os.path.isfile(ckpt_path),
        "device": str(_state["device"]),
        "image_size": IMAGE_SIZE,
        "bottleneck": BOTTLENECK_CHANNELS,
        "use_vae": USE_VAE,
        "use_skip": USE_SKIP_CONNECTIONS,
        "use_attention": USE_ATTENTION,
    })


@app.route("/api/load-model", methods=["POST"])
def api_load_model():
    ckpt = request.json.get("checkpoint") if request.json else None
    if not ckpt:
        ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    try:
        _load_model(ckpt)
        return jsonify({"ok": True, "checkpoint": _state["loaded_checkpoint"],
                        "device": str(_state["device"])})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/compress", methods=["POST"])
def api_compress():
    """Accept an uploaded image, compress, and return results."""
    if _state["model"] is None:
        return jsonify({"error": "Model not loaded"}), 400

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        pil_img = Image.open(file.stream)
        tensor, orig_wh = _pil_to_tensor(pil_img)
        tensor = tensor.to(_state["device"])

        model = _state["model"]
        model.eval()

        # Neural compress
        with torch.no_grad():
            t0 = time.perf_counter()
            recon = model(tensor)
            decode_ms = (time.perf_counter() - t0) * 1000

            z = model.encode(tensor)

        recon_img = recon[0]
        orig_img = tensor[0]

        # Sizes — use the ACTUAL uploaded image dimensions
        orig_w, orig_h = orig_wh
        orig_bytes = orig_w * orig_h * 3  # raw RGB bytes of the real image
        bottleneck_bytes = int(np.prod(z.shape[1:])) * 4
        ratio = orig_bytes / bottleneck_bytes

        # Metrics
        psnr = compute_psnr(recon, tensor)
        ssim = compute_ssim(recon, tensor)

        # JPEG comparison at matched ratio
        # Estimate JPEG quality to roughly match the neural ratio
        jpeg_quality = max(1, min(95, int(100 / ratio)))
        jpeg_b64, jpeg_kb, jpeg_tensor = _jpeg_compress(orig_img, quality=jpeg_quality)
        jpeg_psnr = compute_psnr(jpeg_tensor.unsqueeze(0), tensor.cpu())
        jpeg_ssim = compute_ssim(jpeg_tensor.unsqueeze(0), tensor.cpu())

        return jsonify({
            "original": _tensor_to_b64(orig_img),
            "neural": _tensor_to_b64(recon_img),
            "jpeg": jpeg_b64,
            "metrics": {
                "psnr": round(psnr, 2),
                "ssim": round(ssim, 4),
                "ratio": round(ratio, 1),
                "bottleneck_kb": round(bottleneck_bytes / 1024, 2),
                "original_kb": round(orig_bytes / 1024, 2),
                "original_resolution": f"{orig_w}×{orig_h}",
                "decode_ms": round(decode_ms, 2),
            },
            "jpeg_metrics": {
                "psnr": round(jpeg_psnr, 2),
                "ssim": round(jpeg_ssim, 4),
                "quality": jpeg_quality,
                "size_kb": round(jpeg_kb, 2),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────── Main ──────────────────────────────────────
if __name__ == "__main__":
    # Auto-load model if checkpoint exists
    ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    if os.path.isfile(ckpt):
        print(f"Loading checkpoint: {ckpt}")
        _load_model(ckpt)
    else:
        print("No checkpoint found. Loading untrained model.")
        _load_model()

    print("Starting Neural Texture Compression Dashboard...")
    app.run(host="0.0.0.0", port=5050, debug=True)
