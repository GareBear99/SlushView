"""SlushView architecture + training config (single source of truth).

Design choices vs Zero123++ / Wonder3D, deliberately:
- 8 views in ONE tiled pass (2 rows x 4 cols), azimuth every 45deg:
  exact left (270), right (90) AND exact back (180). Zero123++ has
  no exact back (150/210 flank it); Wonder3D has exact back but
  only 6 views at 256px. SlushView tile = 8 x 256 = 1024x512 latent
  grid, same one-pass consistency trick, better cardinal coverage.
- Cross-view attention in the UNet (views attend to each other),
  camera-pose embedding per tile cell (azimuth/elevation/FOV
  sinusoidal -> MLP), reference-image cross-attention from OUR OWN
  image encoder (no CLIP, no external weights anywhere).
- Cross-domain head like Wonder3D: colour + normal per view,
  domain embedding switches head. Normals feed reconstruction.
- Latent diffusion, our own VAE trained on our renders. No SD
  weights, no Objaverse, no external dataset: commercial-clean.
- Few-step distilled student for CPU int8 (see SLUSHVIEW.md).
"""
from dataclasses import dataclass, field

# Tile layout row-major, azimuth degrees relative to front, elevation 0
# for cardinals/diagonals in v0 (elevation jitter is a training aug,
# conditioned, so v1 can ask for +/-20 like Zero123++).
VIEWS = [
    {"azimuth": 45,  "elevation": 0}, {"azimuth": 90,  "elevation": 0},
    {"azimuth": 135, "elevation": 0}, {"azimuth": 180, "elevation": 0},
    {"azimuth": 225, "elevation": 0}, {"azimuth": 270, "elevation": 0},
    {"azimuth": 315, "elevation": 0}, {"azimuth": 0,   "elevation": 0},
]
TILE_ROWS, TILE_COLS = 2, 4
VIEW_PX = 256          # per-view resolution v0 (512 = v1, pool permitting)
DOMAINS = ("colour", "normal")

@dataclass
class Arch:
    vae_latent_channels: int = 4
    vae_downsample: int = 8            # 256px view -> 32x32 latent
    unet_base_channels: int = 256  # 320 measured 667M total (torch_model.py);
    # 256 + VAE(96,192,384,384) + ref ViT depth6 = 433M, T4-trainable
    unet_channel_mult: tuple = (1, 2, 4, 4)
    unet_res_blocks: int = 2
    cross_view_attention: bool = True  # MV-attention across tile cells
    cross_domain_attention: bool = True
    pose_embedding_dim: int = 256      # az/el/fov sinusoidal -> MLP
    ref_encoder: str = "slushview-vit-small (ours, trained from scratch)"
    ref_embedding_dim: int = 768
    params_m_estimate: int = 433  # measured, torch_model.param_counts       # UNet+VAE+encoder, T4-trainable

@dataclass
class Train:
    # Pool: Colab T4 first, Kaggle reserve, lanes-full only,
    # checkpoint handoff between pool workers (existing pool rules).
    pool: str = "colab-t4-first/kaggle-reserve"
    precision: str = "bf16-mixed (fp16 on T4)"
    batch_views: int = 8               # one object = one tile per step
    grad_accum: int = 4
    lr: float = 1e-4
    stages: tuple = (
        "0: VAE on own renders",
        "1: MV-attention + pose, colour only, synthetic primitives",
        "2: + cross-domain normal head, Gary asset renders",
        "3: few-step consistency distillation -> CPU int8 student",
    )
    data: str = ("OWN ONLY: procedural primitive/character renders "
                 "(slushview/render.py) + Blender renders of Gary's "
                 "own packs/avatar; no Objaverse/external sets")
    commercial_ok: bool = True

ARCH, TRAIN = Arch(), Train()
