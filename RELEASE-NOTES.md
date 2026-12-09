# SlushView first release — Human-96

Separated from SlushAI. Views only.

# SlushView

SlushView is the multi-view model only. It is separate from SlushAI.

- Input: one front reference picture.
- Output: 8 azimuth colour views (every 45 degrees, exact right/back/left) plus normal maps, on CPU.
- It does not make meshes, texture, feather, or topology. Those are SlushAI pipeline stages: https://github.com/GareBear99/SlushAI
- Repo: https://github.com/GareBear99/SlushView

## First release: SlushView-Human-96

Stable checkpoint, not every training change. Base-24 UNet CNN, 1.89M params, native 96px.
Held-out colour PSNR 19.69, back-180 18.68, silhouette IoU 0.525, views 2.9s in SlushAI 72s CPU chain.
Honest limits: pale/washed, side views front-ish, normals not reconstruction-grade.

![SlushView-Human-96 turntable](https://raw.githubusercontent.com/GareBear99/SlushView/main/preview/slushview-human96-turntable-20261209.gif)

![SlushView-Human-96 preview](https://raw.githubusercontent.com/GareBear99/SlushView/main/preview/slushview-human96-preview-20261209.png)


## Separation

SlushView releases = model weights + view code checkpoints.
SlushAI releases = whole pipeline. Do not mix them.
Update both repos together when SlushView changes; preview, speeds/stats, components current.
