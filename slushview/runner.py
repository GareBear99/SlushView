"""SlushView runner: honours the existing SlushAI multiview contract.

Contract (multiview.synthesize / SLUSHAI_MULTIVIEW_CMD):
    runner front.png outdir  ->  view_azNNN.png files in outdir
SlushView writes 8 colour views (azimuth every 45deg, exact
90/180/270) at 256px. Proof weights (numpy MLP, 32px internally,
nearest-upscaled) until pool-trained diffusion weights land at
SLUSHVIEW_WEIGHTS; provenance in the manifest says which.
"""
import os, sys
import numpy as np
from PIL import Image
from .config import VIEWS, VIEW_PX
from .model import SlushViewProof, PX

def synthesize(front_png, outdir, weights=None):
    weights = weights or os.environ.get("SLUSHVIEW_WEIGHTS")
    os.makedirs(outdir, exist_ok=True)
    front = np.asarray(Image.open(front_png).convert("RGB")
                       .resize((64, 64)), np.float32) / 255.0
    if weights and os.path.exists(weights):
        model = SlushViewProof.load(weights)
        source = "slushview-proof-weights"
    else:
        model = SlushViewProof()  # untrained scaffold, honest label
        source = "slushview-untrained-scaffold"
    written = []
    for v in VIEWS:
        az = v["azimuth"]
        img = model.predict(front, az)
        im = Image.fromarray((img*255).astype(np.uint8)).resize(
            (VIEW_PX, VIEW_PX), Image.NEAREST)
        name = f"view_az{az:03d}.png"
        im.save(os.path.join(outdir, name))
        written.append(name)
    return {"model": "slushview-v0", "source": source, "views": written,
            "commercial_ok": True,
            "weights_license": "ours (own architecture, own data)"}

if __name__ == "__main__":
    print(synthesize(sys.argv[1], sys.argv[2],
                     sys.argv[3] if len(sys.argv) > 3 else None))
