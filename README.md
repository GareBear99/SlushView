# SlushView

SlushAI's own multi-view synthesis model. One front reference in,
8 consistent views out (azimuth every 45 degrees, exact right 90 /
back 180 / left 270) plus normal maps — our architecture, our
training data only, our weights. Commercial-clean by construction:
no CC-BY-NC weights, no territory-excluded licence, no external
dataset.

## Why
Zero123++ weights are non-commercial only. Wonder3D (MIT) is the
interim commercial route in SlushAI. SlushView is the end state.

## Status
Scaffold + synthetic proof. Numpy proof model trained on our own
procedural renders: held-out PSNR 18.86 vs 17.97 copy-front
baseline, exact back 19.33 vs 18.10 (proof/proof-report.json).
This proves the data contract and trainability, not view quality.
Diffusion model (own VAE, cross-view attention, pose embedding,
own reference encoder, colour+normal heads) trains in stages on
the Colab/Kaggle pool — see SLUSHVIEW.md for architecture,
learning ledger, and release plan.

## Layout
- `slushview/config.py` — architecture/training source of truth
- `slushview/render.py` — own procedural training-data generator
- `slushview/model.py` — numpy proof model
- `slushview/runner.py` — SlushAI multiview runner contract
- `slushview/learning.py` — license-gated learning ledger
- `slushview/train_synthetic.py` — proof training/evaluation

## Runner contract
`python3 -m slushview.runner front.png outdir` writes
`view_azNNN.png` files, same contract SlushAI's multiview
synthesis, manifest, and consistency controller already consume.

Licence: to be decided by Gary before first weights release.
