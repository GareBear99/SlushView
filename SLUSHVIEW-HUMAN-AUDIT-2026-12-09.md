# SlushView-Human audit + 96px training (2026-12-09)

## Audit findings
- **Data**: `slushview-human/train` 135 + `test` 40 variants of Gary's
  `our-human.blend` (correct human; reference render
  `anime-eevee-preset/droid-texture-human/human-droid-mtoon.png`),
  8 azimuths × colour+normal, Cycles CPU 4spp, white bg, nipples
  collection hidden, **96px native** (`slushview/render_human_dataset.py`;
  its docstring says 128px/EEVEE — stale, code is 96px/Cycles).
  Variations: arm/head/spine/leg pose, proportions, hair on/off+scale,
  sun angle/energy, camera elevation/ortho. Held-out = unseen combos
  of the **same single character**, not unseen characters.
- **Old training threw away resolution**: `train_human.py` PX=64
  downscaled the 96px renders (56% of pixels discarded).
- **Weights**: `slushview-human/slushview-human.pt` 7.3MB, UNet CNN
  base24, 1.89M params, front→8×(colour+normal), 40ep/264s, init from
  procedural CNN (`slushview-cnn/`, 2000 obj, 20.72 dB). The 433M
  latent-diffusion (`torch_model.py`/`train_pool.py`) is scaffold
  only, never pool-trained — no quality claim attaches to it.
- **Normal head is below trivial baseline**: constant-grey normal
  scores 26.37 dB vs model ~21.5 dB; GT normal magnitude on fg is
  0.437 (not unit). Normals are not reconstruction-grade.
- `proof/correct-human-views/view_az*.png` are washed-out/pale vs
  the clear `front.png`; PSNR against them is white-bg inflated.

## This run: native 96px (`slushview/train_human_96.py`)
Init from old 64px human weights (fully-conv, res-agnostic),
120 train / 15 val (checkpoint selection) / 40 test untouched,
24 epochs, EMA, flip+roll augmentation, gradient loss, CPU
(shared 1.5-CPU cell; 1520s wall). Weights:
`slushview-human-96/slushview-human-96.pt` (sha256 in report.json).

## Measured (40-variant held-out test)
| model | mean colour PSNR | back180 | normal PSNR | silhouette IoU | normal ang. err |
|---|---|---|---|---|---|
| old weights @64px | 20.16 | 19.13 | 19.98 | — | — |
| old weights @96px zero-shot | 19.42 | 18.19 | 21.04 | 0.463 | 74.4° |
| **new @96px** | **19.69** | **18.68** | **21.45** | **0.525** | **65.7°** |
| copy-front @96px | 18.61 | 17.04 | — | — | — |

Per-azimuth new96 colour: 45:21.59 90:19.49 135:18.51 180:18.68
225:18.72 270:19.48 315:21.33. New96 downscaled to 64px = 20.02 dB
(slightly below old@64 20.16 — the gain is at native res/silhouette,
not a free lunch). Best val (15) 20.07 dB @ ep23; still improving
slowly at cutoff, more epochs would help marginally.

## Visual proof (looked at, not just measured)
- `slushview-human-96/sheet.png` — held-out front/pred/true 90/180/270.
- `slushview-human-96/correct-human-front-sheet.png` — correct human
  `front.png` input → predicted 8 views + normals.
- Honest visual verdict: predictions are pale/washed, hair shifts
  black→reddish-brown, az90/270 stay front-ish vs true profiles
  (IoU 0.45/0.48), arms-down pose is outside the T-pose-ish training
  variants. Structure/azimuth ordering is right; fidelity is not
  Printara-grade and not close yet.

## NCO dense topology / Printara quality — where it factors
- Dense topology is **downstream**: `slushai2/mesh.py` remesh +
  `presets.py` tiers (draft 300k tris/2K tex, print_ready 2M/8K,
  print_ready_max 5M/8K), texture a **separate** pass
  (`slushai2/texture.py`). The 96px colour head is view evidence,
  never the texture; do not upscale it as one.
- What views owe that stage: silhouette agreement (IoU 0.463→0.525
  this run) and normal accuracy (still poor, above). Those, not
  colour PSNR, are the topology-relevant gates
  (`slushview/topology_metrics.py`, `slushview-human-96/topology-metrics.json`).
- **NCO "instant dense topology" mathematics: no definition/spec
  found in workspace or memory (2026-12-09). Not implemented, not
  claimed.** When defined it slots into the remesh/reconstruction
  stage, not view training. Gary to supply the spec.
  *(Superseded later 2026-12-09: implemented as the canonical
  `slushai2/nco.py` stage — adaptive residual 5120/20480 engine +
  guide Loop/P97 engine, `NCO-DENSE.md`; the 96px weights are now
  wired as the `cpu_pipeline` default. This audit's view-quality
  measurements above are unchanged.)*
- Printara quality = hosted multi-pass generator + dense remesh +
  separate 8K texture + watertight print-prep + curation. This run
  improves view evidence only; it does not close that gap.

## Next steps (in order of leverage)
1. Re-render dataset at 192/256px in Blender (arms-down + T-pose
   mix, fix normal pass to unit magnitude, match front.png exposure)
   — data, not epochs, is the ceiling. Then train 128px.
2. Normal-head loss reweight / unit-normalize targets; gate on
   angular error + IoU, not normal PSNR.
3. More characters/assets (single-character data cannot generalize).
4. Pool diffusion stages per TRAINING.md when GPU quota allows.
