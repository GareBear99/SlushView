"""SlushView diffusion model — pure PyTorch, no external weights.

Architecture (slushview/config.py is the design source of truth):
- Own VAE: 256px view -> 32x32x4 latent (downsample 8). No SD weights.
- Latent-diffusion UNet over 8 views at once. Views are a batch-like
  axis (B, V, C, h, w) internally; tile_latents()/untile_latents()
  convert to/from the 2x4 tiled image (1024x512 px, 128x64 latent)
  that the runner contract speaks. One pass = views denoise together.
- Cross-view (MV) attention: at attention levels every spatial token
  attends across the V view cells, so left/right/back see each other
  while denoising — consistency by construction, not post-hoc.
- Cross-domain attention is the same mechanism with V=16 cells
  (8 colour + 8 normal, domain embedding per cell, stage 2): a colour
  cell attends its own normal cell and every other view/domain.
- Camera-pose embedding per cell: (azimuth, elevation, fov) sinusoids
  -> MLP, added to the timestep embedding.
- Reference cross-attention from OUR OWN ViT image encoder trained
  from scratch (no CLIP). Classifier-free guidance via a learned null
  reference token + reference dropout in training.

Images everywhere are float in [-1, 1]. Latents are VAE mean/sample
multiplied by cfg.latent_scale (recalibrate from stage-0 latent-std
logs before stage 1; 0.18215 is only an initial guess).

Run directly for parameter counts + a CPU smoke forward at the small
config:  python -m slushview.torch_model
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ARCH, TILE_COLS, TILE_ROWS, VIEW_PX, VIEWS


@dataclass
class SlushViewConfig:
    view_px: int = VIEW_PX
    latent_channels: int = ARCH.vae_latent_channels
    latent_scale: float = 0.18215
    vae_channels: tuple = (96, 192, 384, 384)
    vae_res_blocks: int = 2
    unet_base: int = ARCH.unet_base_channels
    unet_mult: tuple = ARCH.unet_channel_mult
    unet_res_blocks: int = ARCH.unet_res_blocks
    attn_levels: tuple = (1, 2, 3)     # levels (of 0..3) with MV+ref attn
    pose_dim: int = ARCH.pose_embedding_dim
    ref_dim: int = ARCH.ref_embedding_dim
    ref_depth: int = 6
    ref_heads: int = 12
    ref_patch: int = 16
    n_domains: int = 2                 # 0 colour, 1 normal
    dropout: float = 0.0

    @classmethod
    def small(cls):
        """CPU-smoke config: same topology, tiny widths, 64px views."""
        return cls(view_px=64, vae_channels=(32, 64, 128, 128),
                   unet_base=64, pose_dim=64, ref_dim=192,
                   ref_depth=2, ref_heads=6)

    def to_dict(self):
        d = dict(self.__dict__)
        for k in ("vae_channels", "unet_mult", "attn_levels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for k in ("vae_channels", "unet_mult", "attn_levels"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def _gn(c):
    return nn.GroupNorm(min(32, c), c)


def _sinusoid(x, dim):
    """x: (...,) radians/values -> (..., dim) sin/cos embedding."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) *
                      torch.arange(half, device=x.device,
                                   dtype=torch.float32) / half)
    args = x.float()[..., None] * freqs
    return torch.cat([args.sin(), args.cos()], dim=-1)


# ---------------------------------------------------------------- VAE
class ResBlock(nn.Module):
    """Pre-norm residual block, optional conditioning vector (FiLM add)."""

    def __init__(self, cin, cout, cond_dim=0, dropout=0.0):
        super().__init__()
        self.norm1, self.conv1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.cond = (nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, cout))
                     if cond_dim else None)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.cond is not None and cond is not None:
            h = h + self.cond(cond)[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class VAE(nn.Module):
    """Our own KL VAE. encode -> (mean, logvar); decode latent -> image."""

    def __init__(self, cfg):
        super().__init__()
        ch, rb, lc = cfg.vae_channels, cfg.vae_res_blocks, cfg.latent_channels
        self.cfg = cfg
        self.enc_in = nn.Conv2d(3, ch[0], 3, padding=1)
        enc, cin = [], ch[0]
        for i, c in enumerate(ch):
            for _ in range(rb):
                enc.append(ResBlock(cin, c)); cin = c
            if i < len(ch) - 1:
                enc.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.enc = nn.ModuleList(enc)
        self.enc_mid = ResBlock(ch[-1], ch[-1])
        self.enc_out = nn.Sequential(_gn(ch[-1]), nn.SiLU(),
                                     nn.Conv2d(ch[-1], 2 * lc, 3, padding=1))
        self.dec_in = nn.Conv2d(lc, ch[-1], 3, padding=1)
        self.dec_mid = ResBlock(ch[-1], ch[-1])
        dec, cin = [], ch[-1]
        for i, c in enumerate(reversed(ch)):
            for _ in range(rb):
                dec.append(ResBlock(cin, c)); cin = c
            if i < len(ch) - 1:
                dec.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, c, 3, padding=1)))
        self.dec = nn.ModuleList(dec)
        self.dec_out = nn.Sequential(_gn(ch[0]), nn.SiLU(),
                                     nn.Conv2d(ch[0], 3, 3, padding=1))

    def encode(self, x):
        h = self.enc_in(x)
        for m in self.enc:
            h = m(h)
        mean, logvar = self.enc_out(self.enc_mid(h)).chunk(2, dim=1)
        return mean, logvar.clamp(-30, 20)

    def decode(self, z):
        h = self.dec_mid(self.dec_in(z))
        for m in self.dec:
            h = m(h)
        return self.dec_out(h)

    def forward(self, x, sample=True):
        mean, logvar = self.encode(x)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar) \
            if sample else mean
        return self.decode(z), mean, logvar


# ------------------------------------------------------- ref encoder
class RefEncoder(nn.Module):
    """Our own ViT-small-style reference encoder (trained from scratch).

    256px front, patch 16 -> 256 tokens of ref_dim. No CLIP weights.
    """

    def __init__(self, cfg):
        super().__init__()
        d, p = cfg.ref_dim, cfg.ref_patch
        n = (cfg.view_px // p) ** 2
        self.patch = nn.Conv2d(3, d, p, stride=p)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, cfg.ref_heads, dim_feedforward=4 * d, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(
            layer, cfg.ref_depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, img):                       # (B,3,H,W) in [-1,1]
        tok = self.patch(img).flatten(2).transpose(1, 2)
        return self.norm(self.blocks(tok + self.pos[:, :tok.shape[1]]))


# ------------------------------------------------------------- UNet
class AttentionBlock(nn.Module):
    """MV self-attention across view cells + reference cross-attention.

    x: (B, V, C, h, w); ref: (B, N, ref_dim). MV attention runs per
    spatial position over the V axis (colour+normal cells included in
    stage 2, which is what makes it cross-domain too); reference
    attention runs per view-token over the reference tokens.
    """

    def __init__(self, c, ref_dim):
        super().__init__()
        self.heads = max(1, c // 64)
        self.mv_norm = _gn(c)
        self.mv_qkv = nn.Linear(c, 3 * c)
        self.mv_out = nn.Linear(c, c)
        self.ref_norm = _gn(c)
        self.ref_q = nn.Linear(c, c)
        self.ref_kv = nn.Linear(ref_dim, 2 * c)
        self.ref_out = nn.Linear(c, c)

    def _attn(self, q, k, v):
        # (..., L, C) with head split on last dim
        def split(t):
            s = t.shape
            return t.reshape(*s[:-1], self.heads, s[-1] // self.heads) \
                    .transpose(-3, -2)
        o = F.scaled_dot_product_attention(split(q), split(k), split(v))
        return o.transpose(-3, -2).reshape(q.shape)

    def forward(self, x, ref):
        b, v, c, h, w = x.shape
        # MV: tokens = view cells at each spatial position
        t = self.mv_norm(x.reshape(b * v, c, h, w)).reshape(b, v, c, h * w)
        t = t.permute(0, 3, 1, 2)                       # (B, hw, V, C)
        q, k, vv = self.mv_qkv(t).chunk(3, dim=-1)
        attn = self.mv_out(self._attn(q, k, vv))        # (B, hw, V, C)
        x = x + attn.permute(0, 2, 3, 1).reshape(b, v, c, h, w)
        # reference cross-attention per view token
        t = self.ref_norm(x.reshape(b * v, c, h, w))
        t = t.reshape(b, v * h * w, c)
        q = self.ref_q(t)
        k, vv = self.ref_kv(ref).chunk(2, dim=-1)
        t = self.ref_out(self._attn(q, k, vv))
        return x + t.reshape(b, v, h * w, c).permute(0, 1, 3, 2) \
                    .reshape(b, v, c, h, w)


class PoseEmbedding(nn.Module):
    """(azimuth, elevation, fov) degrees -> pose_dim, per view cell."""

    def __init__(self, pose_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(6 * 32, pose_dim), nn.SiLU(),
                                 nn.Linear(pose_dim, pose_dim))

    def forward(self, poses):                     # (B, V, 3) degrees
        rad = poses.float() * (math.pi / 180.0)
        feats = torch.cat([_sinusoid(rad[..., i], 32) for i in range(3)] +
                          [_sinusoid(rad[..., i] * 2, 32) for i in range(3)],
                          dim=-1)
        return self.mlp(feats)


class MVUNet(nn.Module):
    """Epsilon-prediction UNet over view cells (B, V, Cl, h, w)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        chans = [cfg.unet_base * m for m in cfg.unet_mult]
        pd, rb = cfg.pose_dim, cfg.unet_res_blocks
        self.time_mlp = nn.Sequential(nn.Linear(pd, 4 * pd), nn.SiLU(),
                                      nn.Linear(4 * pd, pd))
        self.pose = PoseEmbedding(pd)
        self.domain = nn.Embedding(cfg.n_domains, pd)
        self.in_conv = nn.Conv2d(cfg.latent_channels, chans[0], 3, padding=1)
        self.downs, self.downsample = nn.ModuleList(), nn.ModuleList()
        cin = chans[0]
        for i, c in enumerate(chans):
            blocks = []
            for _ in range(rb):
                blocks.append(ResBlock(cin, c, pd, cfg.dropout)); cin = c
                if i in cfg.attn_levels:
                    blocks.append(AttentionBlock(c, cfg.ref_dim))
            self.downs.append(nn.ModuleList(blocks))
            self.downsample.append(
                nn.Conv2d(c, c, 3, stride=2, padding=1)
                if i < len(chans) - 1 else nn.Identity())
        self.mid = nn.ModuleList([
            ResBlock(chans[-1], chans[-1], pd, cfg.dropout),
            AttentionBlock(chans[-1], cfg.ref_dim),
            ResBlock(chans[-1], chans[-1], pd, cfg.dropout)])
        self.ups, self.upsample = nn.ModuleList(), nn.ModuleList()
        cin = chans[-1]
        for i, c in enumerate(reversed(chans)):
            blocks = []
            for j in range(rb):
                blocks.append(ResBlock(cin + (c if j == 0 else 0), c, pd,
                                       cfg.dropout))
                cin = c
                if (len(chans) - 1 - i) in cfg.attn_levels:
                    blocks.append(AttentionBlock(c, cfg.ref_dim))
            self.ups.append(nn.ModuleList(blocks))
            self.upsample.append(
                nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                              nn.Conv2d(c, c, 3, padding=1))
                if i < len(chans) - 1 else nn.Identity())
        self.out = nn.Sequential(_gn(chans[0]), nn.SiLU(),
                                 nn.Conv2d(chans[0], cfg.latent_channels,
                                           3, padding=1))

    def forward(self, x, t, ref, poses, domain_ids):
        b, v = x.shape[:2]
        cond = (self.time_mlp(_sinusoid(t.float(), self.cfg.pose_dim))
                [:, None, :] + self.pose(poses) + self.domain(domain_ids))
        cond = cond.reshape(b * v, -1)

        def run(blocks, h):                      # h: (B, V, C, hh, ww)
            for m in blocks:
                ckpt = self.training and getattr(self, "grad_ckpt", False) \
                    and torch.is_grad_enabled()
                if isinstance(m, AttentionBlock):
                    h = torch.utils.checkpoint.checkpoint(
                        m, h, ref, use_reentrant=False) if ckpt else m(h, ref)
                else:
                    s = h.shape
                    flat = h.reshape(b * v, *s[2:])
                    out = torch.utils.checkpoint.checkpoint(
                        m, flat, cond, use_reentrant=False) if ckpt \
                        else m(flat, cond)
                    h = out.reshape(b, v, -1, s[3], s[4])
            return h

        h = self.in_conv(x.reshape(b * v, *x.shape[2:])) \
            .reshape(b, v, -1, x.shape[3], x.shape[4])
        skips = []
        for blocks, down in zip(self.downs, self.downsample):
            h = run(blocks, h)
            skips.append(h)
            s = h.shape
            h = down(h.reshape(b * v, *s[2:])).reshape(b, v, s[2],
                                                       s[3] // (2 if s[3] > 1
                                                                and not isinstance(down, nn.Identity) else 1),
                                                       s[4] // (2 if s[4] > 1
                                                                and not isinstance(down, nn.Identity) else 1)) \
                if not isinstance(down, nn.Identity) else h
        h = run(self.mid, h)
        for blocks, up in zip(self.ups, self.upsample):
            skip = skips.pop()
            h = torch.cat([h, skip], dim=2)
            h = run(blocks, h)
            if not isinstance(up, nn.Identity):
                s = h.shape
                h = up(h.reshape(b * v, *s[2:])) \
                    .reshape(b, v, s[2], s[3] * 2, s[4] * 2)
        s = h.shape
        return self.out(h.reshape(b * v, *s[2:])).reshape(b, v, -1,
                                                          s[3], s[4])


# ---------------------------------------------------------- diffusion
class DiffusionSchedule(nn.Module):
    """Cosine-schedule DDPM training + DDIM sampling (1000 steps)."""

    def __init__(self, steps=1000):
        super().__init__()
        s = 0.008
        t = torch.linspace(0, steps, steps + 1)
        f = torch.cos((t / steps + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = (f / f[0]).clamp(min=0.0001, max=0.9999)
        self.register_buffer("alphas_cumprod", alphas_cumprod[1:])
        self.steps = steps

    def q_sample(self, x0, t, noise):
        a = self.alphas_cumprod[t][:, None, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def x0_from_eps(self, x, t, eps):
        a = self.alphas_cumprod[t][:, None, None, None, None]
        return (x - (1 - a).sqrt() * eps) / a.sqrt()

    def ddim_step(self, x, t, t_prev, eps):
        a = self.alphas_cumprod[t][:, None, None, None, None]
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-4, 4)
        if t_prev < 0:
            return x0
        a_prev = self.alphas_cumprod[t_prev]  # scalar, broadcasts
        return a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps


def default_poses(batch=1, domains=("colour",), device="cpu"):
    """Poses/domain ids for the canonical 8-view tile (fov 30 nominal;
    procedural renders are orthographic, fov is a conditioning slot)."""
    poses, dom = [], []
    for d, name in enumerate(domains):
        for v in VIEWS:
            poses.append([v["azimuth"], v["elevation"], 30.0])
            dom.append(d)
    poses = torch.tensor(poses, dtype=torch.float32, device=device)
    dom = torch.tensor(dom, dtype=torch.long, device=device)
    return poses[None].expand(batch, -1, -1), dom[None].expand(batch, -1)


def tile_latents(x):
    """(B, V=8, C, h, w) -> (B, C, 2h, 4w) runner tile."""
    b, v, c, h, w = x.shape
    assert v == TILE_ROWS * TILE_COLS, v
    return x.reshape(b, TILE_ROWS, TILE_COLS, c, h, w) \
            .permute(0, 3, 1, 4, 2, 5).reshape(b, c, TILE_ROWS * h,
                                               TILE_COLS * w)


def untile_latents(tile):
    b, c, h, w = tile.shape
    hh, ww = h // TILE_ROWS, w // TILE_COLS
    return tile.reshape(b, c, TILE_ROWS, hh, TILE_COLS, ww) \
               .permute(0, 2, 4, 1, 3, 5) \
               .reshape(b, TILE_ROWS * TILE_COLS, c, hh, ww)


# -------------------------------------------------------------- model
class SlushViewModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or SlushViewConfig()
        self.vae = VAE(self.cfg)
        self.ref_encoder = RefEncoder(self.cfg)
        self.unet = MVUNet(self.cfg)
        self.schedule = DiffusionSchedule()
        self.null_ref = nn.Parameter(torch.randn(1, 1, self.cfg.ref_dim)
                                     * 0.02)

    def encode_views(self, images, sample=True):
        """(B, V, 3, H, W) in [-1,1] -> scaled latents (B, V, Cl, h, w)."""
        b, v = images.shape[:2]
        mean, logvar = self.vae.encode(images.reshape(b * v, *images.shape[2:]))
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar) \
            if sample else mean
        return (z * self.cfg.latent_scale).reshape(b, v, *z.shape[1:])

    def decode_views(self, latents):
        b, v = latents.shape[:2]
        img = self.vae.decode(
            (latents / self.cfg.latent_scale)
            .reshape(b * v, *latents.shape[2:]))
        return img.reshape(b, v, *img.shape[1:])

    def ref_tokens(self, front, drop_p=0.0):
        tok = self.ref_encoder(front)
        if self.training and drop_p > 0:
            keep = (torch.rand(front.shape[0], 1, 1, device=front.device)
                    >= drop_p).float()
            tok = tok * keep + self.null_ref * (1 - keep)
        return tok

    def predict_eps(self, noisy, t, front=None, ref=None, poses=None,
                    domain_ids=None, ref_drop_p=0.0):
        if ref is None:
            ref = self.ref_tokens(front, ref_drop_p)
        if poses is None:
            poses, domain_ids = default_poses(noisy.shape[0],
                                              device=noisy.device)
        return self.unet(noisy, t, ref, poses, domain_ids)

    @torch.no_grad()
    def sample(self, front, domains=("colour",), steps=50, guidance=3.0,
               seed=None):
        """DDIM sample view images (B, V, 3, H, W) in [-1, 1]."""
        device = front.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        poses, dom = default_poses(front.shape[0], domains, device)
        v = poses.shape[1]
        lh = self.cfg.view_px // 8
        x = torch.randn(front.shape[0], v, self.cfg.latent_channels,
                        lh, lh, device=device, generator=gen)
        ref = self.ref_encoder(front)
        null = self.null_ref.expand(front.shape[0], ref.shape[1], -1)
        ts = torch.linspace(self.schedule.steps - 1, 0, steps).long()
        for i, t in enumerate(ts):
            tb = torch.full((front.shape[0],), int(t), device=device,
                            dtype=torch.long)
            eps = self.unet(x, tb, ref, poses, dom)
            if guidance != 1.0:
                eps_u = self.unet(x, tb, null, poses, dom)
                eps = eps_u + guidance * (eps - eps_u)
            t_prev = int(ts[i + 1]) if i + 1 < len(ts) else -1
            x = self.schedule.ddim_step(x, tb, t_prev, eps)
        return self.decode_views(x).clamp(-1, 1)


def param_counts(model):
    def n(m):
        return sum(p.numel() for p in m.parameters())
    return {"vae": n(model.vae), "ref_encoder": n(model.ref_encoder),
            "unet": n(model.unet), "total": n(model)}


def smoke():
    torch.manual_seed(0)
    cfg = SlushViewConfig.small()
    model = SlushViewModel(cfg)
    counts = param_counts(model)
    print("small config params:", {k: f"{v/1e6:.2f}M"
                                   for k, v in counts.items()})
    front = torch.randn(2, 3, cfg.view_px, cfg.view_px).clamp(-1, 1)
    views = torch.randn(2, 8, 3, cfg.view_px, cfg.view_px).clamp(-1, 1)
    recon, mean, logvar = model.vae(views.reshape(16, 3, cfg.view_px,
                                                  cfg.view_px))
    print("vae recon", tuple(recon.shape), "latent", tuple(mean.shape))
    lat = model.encode_views(views)
    poses, dom = default_poses(2, ("colour", "normal"))
    lat16 = torch.cat([lat, lat], dim=1)          # colour+normal cells
    t = torch.randint(0, 1000, (2,))
    noise = torch.randn_like(lat16)
    noisy = model.schedule.q_sample(lat16, t, noise)
    eps = model.predict_eps(noisy, t, front=front, poses=poses,
                            domain_ids=dom, ref_drop_p=0.1)
    loss = F.mse_loss(eps, noise)
    loss.backward()
    grad = sum(p.grad.abs().sum().item() for p in model.unet.parameters()
               if p.grad is not None)
    print("unet eps", tuple(eps.shape), f"loss {loss.item():.4f}",
          f"unet grad L1 {grad:.1f}")
    tile = tile_latents(lat)
    assert torch.allclose(untile_latents(tile), lat)
    print("tile", tuple(tile.shape), "roundtrip ok")
    model.eval()
    imgs = model.sample(front[:1], domains=("colour", "normal"), steps=4)
    print("sample", tuple(imgs.shape),
          f"range [{imgs.min():.2f}, {imgs.max():.2f}]")
    with torch.device("meta"):  # count full config without allocating
        fc = param_counts(SlushViewModel(SlushViewConfig()))
    print("full config params:", {k: f"{v/1e6:.1f}M"
                                  for k, v in fc.items()})
    return counts, fc


if __name__ == "__main__":
    smoke()
