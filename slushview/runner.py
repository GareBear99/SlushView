"""SlushView runner: honours the existing SlushAI multiview contract.

Contract: runner front.png outdir -> view_azNNN.png (+ normal_azNNN.png)
Preference order, provenance always labelled in the return dict:
1. CNN weights (slushview-cnn/slushview-cnn.pt or $SLUSHVIEW_CNN_WEIGHTS)
   if torch is importable — 8 colour+normal views, one pass.
2. Proof MLP weights ($SLUSHVIEW_WEIGHTS).
3. Untrained scaffold, honest label.
"""
import os, sys
import numpy as np
from PIL import Image
from .config import VIEWS, VIEW_PX
from .model import SlushViewProof

CNN_DEFAULT = os.path.join(os.path.dirname(__file__), "..",
                           "slushview-cnn", "slushview-cnn.pt")

def _save(img, path):
    Image.fromarray((np.clip(img, 0, 1)*255).astype(np.uint8)).resize(
        (VIEW_PX, VIEW_PX), Image.BILINEAR).save(path)

def synthesize(front_png, outdir, weights=None):
    os.makedirs(outdir, exist_ok=True)
    cnn_w = os.environ.get("SLUSHVIEW_CNN_WEIGHTS", CNN_DEFAULT)
    if os.path.exists(cnn_w):
        try:
            import torch
            from .cnn import SlushViewCNN
            ckpt = torch.load(cnn_w, map_location="cpu", weights_only=True)
            base = ckpt["e1.c1.weight"].shape[0]
            model = SlushViewCNN(base=base)
            model.load_state_dict(ckpt)
            front = np.asarray(Image.open(front_png).convert("RGB")
                               .resize((64, 64)), np.float32) / 255.0
            views = model.predict_views(front)
            written = []
            for az, (colour, normal) in sorted(views.items()):
                _save(colour, os.path.join(outdir, f"view_az{az:03d}.png"))
                _save(normal, os.path.join(outdir, f"normal_az{az:03d}.png"))
                written.append(f"view_az{az:03d}.png")
            return {"model": "slushview-v0", "source": "slushview-cnn-weights",
                    "views": written, "normals": True, "commercial_ok": True,
                    "weights_license": "ours (own architecture, own data)"}
        except ImportError:
            pass  # no torch: fall through to numpy proof, labelled
    weights = weights or os.environ.get("SLUSHVIEW_WEIGHTS")
    front = np.asarray(Image.open(front_png).convert("RGB")
                       .resize((64, 64)), np.float32) / 255.0
    if weights and os.path.exists(weights):
        model, source = SlushViewProof.load(weights), "slushview-proof-weights"
    else:
        model, source = SlushViewProof(), "slushview-untrained-scaffold"
    written = []
    for v in VIEWS:
        az = v["azimuth"]
        _save(model.predict(front, az),
              os.path.join(outdir, f"view_az{az:03d}.png"))
        written.append(f"view_az{az:03d}.png")
    return {"model": "slushview-v0", "source": source, "views": written,
            "commercial_ok": True,
            "weights_license": "ours (own architecture, own data)"}

if __name__ == "__main__":
    print(synthesize(sys.argv[1], sys.argv[2],
                     sys.argv[3] if len(sys.argv) > 3 else None))
