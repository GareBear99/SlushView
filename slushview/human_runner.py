"""SlushView-Human runner: picture -> 8 azimuth colour+normal views.

Torch+PIL+numpy only (no scipy), so it runs under .venv-sv/bin/python
where torch lives, while the CPU mesh stage runs under system python
where scipy lives. slushai2.cpu_pipeline bridges the two.

Weights: the native-96px weights (slushview-human-96/, audit
SLUSHVIEW-HUMAN-AUDIT-2026-12-09.md) are the default when present --
same fully-conv base-24 SlushViewCNN architecture as the old 64px
weights (verified: identical 74-tensor state dict shapes, loads
strict, runs at 96px), so they are a drop-in replacement; only the
input resize changes (64px -> 96px, the renders' native resolution).
The old 64px weights remain the fallback and can be forced with
--weights / $SLUSHVIEW_HUMAN_WEIGHTS. Model resolution is inferred
from the weights path ("-96" -> 96px, else 64px) and can be forced
with model_px / $SLUSHVIEW_HUMAN_PX / the 4th CLI argument.

Contract: python -m slushview.human_runner PICTURE OUTDIR [WEIGHTS [PX]]
Writes OUTDIR/front.png (alpha composited on white, original framing),
view_azNNN.png + normal_azNNN.png at 256px (model_px output, bilinear
upscale), and prints a JSON provenance dict.
"""
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_96 = os.path.join(ROOT, "slushview-human-96",
                          "slushview-human-96.pt")
WEIGHTS_64 = os.path.join(ROOT, "slushview-human", "slushview-human.pt")
DEFAULT_WEIGHTS = WEIGHTS_96 if os.path.exists(WEIGHTS_96) else WEIGHTS_64
AZIMUTHS = list(range(0, 360, 45))


def infer_model_px(weights):
    """Native training resolution for a weights file, by name."""
    return 96 if "-96" in os.path.basename(weights) else 64


def composite_white(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def square_pad(im, fill=(255, 255, 255)):
    s = max(im.size)
    sq = Image.new("RGB", (s, s), fill)
    sq.paste(im, ((s - im.size[0]) // 2, (s - im.size[1]) // 2))
    return sq


def synthesize_human(picture, outdir, weights=None, view_px=256,
                     model_px=None):
    import torch
    from .cnn import SlushViewCNN

    weights = weights or os.environ.get("SLUSHVIEW_HUMAN_WEIGHTS",
                                         DEFAULT_WEIGHTS)
    if not os.path.exists(weights):
        raise FileNotFoundError(f"SlushView-Human weights not found: {weights}")
    if model_px is None:
        env_px = os.environ.get("SLUSHVIEW_HUMAN_PX")
        model_px = int(env_px) if env_px else infer_model_px(weights)
    model_px = int(model_px)
    os.makedirs(outdir, exist_ok=True)
    front_im = composite_white(picture)
    front_im.save(os.path.join(outdir, "front.png"))
    front = np.asarray(square_pad(front_im).resize((model_px, model_px)),
                       np.float32) / 255.0
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    base = ckpt["e1.c1.weight"].shape[0]
    model = SlushViewCNN(base=base)
    model.load_state_dict(ckpt)
    views = model.predict_views(front)
    written = []
    for az in AZIMUTHS:
        colour, normal = views[az]
        for img, name in ((colour, f"view_az{az:03d}.png"),
                          (normal, f"normal_az{az:03d}.png")):
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)) \
                .resize((view_px, view_px), Image.BILINEAR) \
                .save(os.path.join(outdir, name))
        written.append(f"view_az{az:03d}.png")
    with open(weights, "rb") as fh:
        weights_sha256 = hashlib.sha256(fh.read()).hexdigest()
    return {"model": f"slushview-human-{model_px}",
            "source": "slushview-human-weights",
            "weights": os.path.abspath(weights),
            "weights_sha256": weights_sha256, "base": int(base),
            "views": written, "normals": True, "view_px": view_px,
            "model_px": model_px,
            "preprocess": f"alpha-on-white, square-pad, {model_px}px",
            "commercial_ok": True,
            "weights_license": "ours (own architecture, own human renders)"}


if __name__ == "__main__":
    print(json.dumps(synthesize_human(
        sys.argv[1], sys.argv[2],
        sys.argv[3] if len(sys.argv) > 3 else None,
        model_px=int(sys.argv[4]) if len(sys.argv) > 4 else None), indent=2))
