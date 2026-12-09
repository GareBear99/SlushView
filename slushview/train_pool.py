"""SlushView pool training — stages 0/1/2/3, checkpoint handoff.

One CLI for every pool worker (Colab T4 first, Kaggle reserve). A run
trains ONE stage for a bounded step/minute budget, writes checkpoints
that the next worker resumes or hands off from, logs a learning-ledger
card, then STOPS AND GATES: advancing a stage is a human decision
after held-out numbers are looked at, never automatic.

Stages (SLUSHVIEW.md / config.Train.stages):
  0  VAE on own renders (colour + normal images, recon + KL)
  1  MV-attention UNet + pose + ref encoder, colour only (8 cells),
     VAE frozen. Init from stage-0 checkpoint (--init-from).
  2  + cross-domain normal cells (16 cells: 8 colour + 8 normal),
     Gary asset renders / Wonder3D MIT targets via --data dir.
     Init from stage-1 checkpoint.
  3  Few-step consistency distillation of the stage-2 teacher into a
     student (same arch; simplified consistency objective, see
     stage3_loss) + dynamic-int8 export for the CPU route.

Data is OURS ONLY: procedural renders (slushview/render.py) or a
directory of own renders / licence-gated targets. A directory dataset
may carry manifest.json {"model": ...}; the learning-ledger licence
gate (slushview/learning.py) is enforced — NC/territory model pixels
(Zero123++, Hunyuan, TRELLIS) are refused as training targets, full
stop. Wonder3D (MIT) / own-render / uploaded pass.

Directory layout (--data dir --data-dir DIR):
  DIR/<object>/front.png
  DIR/<object>/colour_<azimuth>.png    azimuth in 0,45,...,315
  DIR/<object>/normal_<azimuth>.png    (stage 2; optional stage 0/1)
  DIR/manifest.json                    optional {"model": "own-render"}

Checkpoint handoff:
  --init-from CKPT   load compatible weights (previous stage), fresh
                     optimizer/step. Shape mismatches are reported,
                     not silently swallowed.
  --resume CKPT|auto exact resume: weights + optimizer + EMA + step
                     + RNG. 'auto' = newest last.pt in --out.
Checkpoints are written atomically (tmp + rename): last.pt every
--save-every steps and at exit/gate, plus step-<n>.pt snapshots.

Examples:
  python -m slushview.train_pool --stage 0 --steps 20000 --out ckpt/s0
  python -m slushview.train_pool --stage 1 --steps 30000 --out ckpt/s1 \
      --init-from ckpt/s0/last.pt --max-minutes 300
  python -m slushview.train_pool --stage 2 --data dir \
      --data-dir renders/gary-assets --init-from ckpt/s1/last.pt \
      --out ckpt/s2 --steps 20000
  python -m slushview.train_pool --stage 3 --init-from ckpt/s2/last.pt \
      --out ckpt/s3 --steps 8000 --export-int8
"""
import argparse
import copy
import hashlib
import json
import math
import os
import struct
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .config import VIEWS
from .learning import LearningLedger, gate
from .torch_model import (SlushViewConfig, SlushViewModel, default_poses,
                          param_counts)

STAGE_LR = {0: 2e-4, 1: 1e-4, 2: 5e-5, 3: 1e-5}
AZIMUTHS = [v["azimuth"] for v in VIEWS]


# ---------------------------------------------------------------- data
def _to_tensor(img01):
    """(..., H, W, 3) float 0..1 numpy -> (..., 3, H, W) float -1..1."""
    t = torch.from_numpy(np.ascontiguousarray(img01, dtype=np.float32))
    return t.permute(*range(t.ndim - 3), -1, -3, -2) * 2 - 1


class ProceduralData:
    """Unlimited own renders; sample i is seeded, so resume is exact."""

    def __init__(self, px, seed=0):
        self.px, self.seed = px, seed

    def batch(self, indices):
        from .render import make_sample
        fronts, colours, normals = [], [], []
        for i in indices:
            rng = np.random.default_rng(self.seed + int(i))
            s = make_sample(rng, px=self.px)
            fronts.append(s["front"])
            colours.append([s["views"][az]["colour"] for az in AZIMUTHS])
            normals.append([s["views"][az]["normal"] for az in AZIMUTHS])
        return {"front": _to_tensor(np.stack(fronts)),
                "colour": _to_tensor(np.stack(colours)),
                "normal": _to_tensor(np.stack(normals))}


class DirData:
    """Own-render / gated-target directory (layout in module docstring)."""

    def __init__(self, root, px, seed=0):
        self.root, self.px, self.seed = root, px, seed
        manifest = os.path.join(root, "manifest.json")
        if os.path.exists(manifest):
            model = json.load(open(manifest)).get("model", "own-render")
            verdict = gate(model)
            if not verdict["pixels_as_targets"]:
                raise SystemExit(
                    f"REFUSED: {verdict['reason']} (manifest model="
                    f"{model!r}). NC/territory pixels never train "
                    "SlushView; see slushview/learning.py.")
            print(f"data licence gate: {verdict['reason']}")
        self.objects = sorted(
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
            and os.path.exists(os.path.join(root, d, "front.png")))
        if not self.objects:
            raise SystemExit(f"no <object>/front.png under {root}")
        print(f"dir data: {len(self.objects)} objects in {root}")

    def _load(self, path):
        from PIL import Image
        im = Image.open(path).convert("RGB").resize((self.px, self.px))
        return np.asarray(im, dtype=np.float32) / 255.0

    def batch(self, indices):
        fronts, colours, normals = [], [], []
        for i in indices:
            obj = os.path.join(self.root,
                               self.objects[int(i) % len(self.objects)])
            fronts.append(self._load(os.path.join(obj, "front.png")))
            colours.append([self._load(os.path.join(
                obj, f"colour_{az}.png")) for az in AZIMUTHS])
            normals.append([
                self._load(os.path.join(obj, f"normal_{az}.png"))
                if os.path.exists(os.path.join(obj, f"normal_{az}.png"))
                else np.ones((self.px, self.px, 3), np.float32)
                for az in AZIMUTHS])
        return {"front": _to_tensor(np.stack(fronts)),
                "colour": _to_tensor(np.stack(colours)),
                "normal": _to_tensor(np.stack(normals))}


# ------------------------------------------------------------ png write
def write_png(path, img01):
    """Minimal RGB PNG writer (ledger sample cards; no PIL dependency)."""
    h, w, _ = img01.shape
    raw = b"".join(b"\x00" + (np.clip(img01[y], 0, 1) * 255)
                   .astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


# ------------------------------------------------------------- losses
def stage0_loss(model, batch, args):
    imgs = torch.cat([batch["front"][:, None], batch["colour"],
                      batch["normal"]], dim=1)          # (B,17,3,H,W)
    b, v = imgs.shape[:2]
    recon, mean, logvar = model.vae(imgs.reshape(b * v, *imgs.shape[2:]))
    target = imgs.reshape(b * v, *imgs.shape[2:])
    recon_loss = F.l1_loss(recon, target) + F.mse_loss(recon, target)
    kl = -0.5 * (1 + logvar - mean.pow(2) - logvar.exp()).mean()
    loss = recon_loss + args.kl_beta * kl
    return loss, {"recon": recon_loss.item(), "kl": kl.item(),
                  "latent_std": mean.std().item()}


def _latents(model, batch, stage):
    with torch.no_grad():
        colour = model.encode_views(batch["colour"])
        if stage == 1:
            return colour
        return torch.cat([colour,
                          model.encode_views(batch["normal"])], dim=1)


def stage12_loss(model, batch, args, stage):
    lat = _latents(model, batch, stage)
    domains = ("colour",) if stage == 1 else ("colour", "normal")
    poses, dom = default_poses(lat.shape[0], domains, lat.device)
    t = torch.randint(0, model.schedule.steps, (lat.shape[0],),
                      device=lat.device)
    noise = torch.randn_like(lat)
    noisy = model.schedule.q_sample(lat, t, noise)
    eps = model.predict_eps(noisy, t, front=batch["front"], poses=poses,
                            domain_ids=dom, ref_drop_p=args.ref_drop)
    per_cell = (eps - noise).pow(2).mean(dim=(0, 2, 3, 4))   # (V,)
    if stage == 2:
        loss = (args.colour_weight * per_cell[:8].mean()
                + args.normal_weight * per_cell[8:].mean())
        info = {"eps_colour": per_cell[:8].mean().item(),
                "eps_normal": per_cell[8:].mean().item()}
    else:
        loss, info = per_cell.mean(), {}
    return loss, info


def stage3_loss(student, teacher, ema_student, batch, args):
    """Simplified consistency distillation (not full iCT).

    Student predicts x0 from x_t; target is the EMA student evaluated
    at the teacher's one-DDIM-step point x_{t-delta} (boundary: at
    t-delta<=0 the target is the data x0). Colour+normal cells.
    """
    lat = _latents(teacher, batch, 2)
    poses, dom = default_poses(lat.shape[0], ("colour", "normal"),
                               lat.device)
    steps = teacher.schedule.steps
    t = torch.randint(args.distill_delta, steps, (lat.shape[0],),
                      device=lat.device)
    noise = torch.randn_like(lat)
    noisy = teacher.schedule.q_sample(lat, t, noise)
    eps_s = student.predict_eps(noisy, t, front=batch["front"],
                                poses=poses, domain_ids=dom)
    x0_student = teacher.schedule.x0_from_eps(noisy, t, eps_s)
    with torch.no_grad():
        eps_t = teacher.predict_eps(noisy, t, front=batch["front"],
                                    poses=poses, domain_ids=dom)
        t_next = int(t.min().item()) - args.distill_delta
        x_next = teacher.schedule.ddim_step(noisy, t, max(t_next, 0), eps_t)
        t_next_b = (t - args.distill_delta).clamp(min=0)
        eps_ema = ema_student.predict_eps(x_next, t_next_b,
                                          front=batch["front"],
                                          poses=poses, domain_ids=dom)
        target = teacher.schedule.x0_from_eps(x_next, t_next_b, eps_ema)
    loss = F.mse_loss(x0_student, target.detach())
    return loss, {"x0_vs_data": F.mse_loss(x0_student, lat).item()}


# --------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, data, args, stage, device, n=8):
    """Held-out own renders (seed offset). PSNR in dB; stage 1/2/3 use
    one-step x0 prediction at t=250 — a labelled proxy, NOT sample
    quality vs Zero123++/Wonder3D (that needs full sampling + eyeballs).
    """
    model.eval()
    idx = [10_000_000 + i for i in range(n)]
    batch = {k: v.to(device) for k, v in data.batch(idx).items()}
    if stage == 0:
        imgs = batch["colour"].reshape(-1, *batch["colour"].shape[2:])
        recon, _, _ = model.vae(imgs, sample=False)
        mse = F.mse_loss(recon, imgs).item()
    else:
        lat = _latents(model, batch, 1 if stage == 1 else 2)
        domains = ("colour",) if stage == 1 else ("colour", "normal")
        poses, dom = default_poses(lat.shape[0], domains, device)
        t = torch.full((lat.shape[0],), 250, device=device,
                       dtype=torch.long)
        gen = torch.Generator(device=device).manual_seed(1234)
        noise = torch.randn(lat.shape, device=device, generator=gen)
        noisy = model.schedule.q_sample(lat, t, noise)
        eps = model.predict_eps(noisy, t, front=batch["front"],
                                poses=poses, domain_ids=dom)
        x0 = model.schedule.x0_from_eps(noisy, t, eps)
        pred = model.decode_views(x0)
        target = batch["colour"] if stage == 1 else torch.cat(
            [batch["colour"], batch["normal"]], dim=1)
        mse = F.mse_loss(pred.clamp(-1, 1), target).item()
    model.train()
    return -10 * math.log10(max(mse, 1e-12) / 4.0)  # range 2 => peak^2=4


# --------------------------------------------------------- checkpoint
def save_checkpoint(path, model, ema, opt, step, stage, args, scaler,
                    lean=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "format": "slushview-ckpt-v1", "stage": stage, "step": step,
        "config": model.cfg.to_dict(),
        # lean = handoff snapshot (EMA weights only, ~4B/param);
        # full = exact resume (model+EMA+Adam, ~16B/param: 6.9GB at
        # 433M — pool handoff should move lean snapshots, keep last.pt
        # on Drive/Kaggle dataset, not re-upload it every session)
        "model": None if lean else model.state_dict(),
        # lean EMA stored fp16: 0.87GB at 433M vs 1.73GB fp32
        "ema": ({k: (v.half() if v.dtype.is_floating_point else v)
                 for k, v in ema.state_dict().items()} if lean else
                ema.state_dict()) if ema is not None else None,
        "optimizer": None if lean else opt.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "torch_rng": torch.get_rng_state(),
        "args": {k: v for k, v in vars(args).items()},
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_weights(model, path, what):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("ema") or ckpt["model"]
    own = model.state_dict()
    compatible = {k: v for k, v in state.items()
                  if k in own and own[k].shape == v.shape}
    skipped = sorted(set(state) - set(compatible))
    missing = sorted(set(own) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    print(f"{what}: loaded {len(compatible)}/{len(own)} tensors from "
          f"{path} (stage {ckpt.get('stage')}, step {ckpt.get('step')})")
    if skipped:
        print(f"  skipped (shape/absent): {skipped[:8]}"
              f"{'...' if len(skipped) > 8 else ''}")
    if missing:
        print(f"  fresh-init (not in ckpt): {missing[:8]}"
              f"{'...' if len(missing) > 8 else ''}")
    return ckpt


def log_ledger_card(args, batch, stage, step, loss, ckpt_path, ckpt_sha,
                    eval_psnr):
    """Memory card via slushview/learning.py. Observer only: a ledger
    failure must never break training (Sanchez Navi rule)."""
    try:
        card_dir = os.path.join(args.out, "ledger-sample")
        os.makedirs(card_dir, exist_ok=True)
        front = (batch["front"][0].detach().cpu().permute(1, 2, 0).numpy()
                 + 1) / 2
        ref_png = os.path.join(card_dir, "front.png")
        write_png(ref_png, front)
        views = {}
        for i, az in enumerate(AZIMUTHS):
            p = os.path.join(card_dir, f"colour_{az}.png")
            img = (batch["colour"][0, i].detach().cpu()
                   .permute(1, 2, 0).numpy() + 1) / 2
            write_png(p, img)
            views[f"colour_{az}"] = p
        ledger = LearningLedger(args.ledger)
        card = ledger.log_run(
            ref_png, "slushview-v0", views=views,
            consistency={"heldout_psnr_db": eval_psnr,
                         "proxy": "one-step x0 @t250" if stage else "vae recon"},
            inject=None,
            outcome={"kind": "train-stage", "stage": stage, "step": step,
                     "loss": loss, "checkpoint": ckpt_path,
                     "checkpoint_sha256": ckpt_sha,
                     "data": args.data, "data_dir": args.data_dir})
        print(f"ledger card {card['card_hash'][:12]} "
              f"(gate pixels={card['gate']['pixels_as_targets']})")
    except Exception as e:  # observer never mutates/breaks the run
        print(f"ledger logging failed (training unaffected): {e}")


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", type=int, required=True, choices=[0, 1, 2, 3])
    p.add_argument("--steps", type=int, default=1000,
                   help="total optimizer steps for this stage run")
    p.add_argument("--out", required=True, help="checkpoint directory")
    p.add_argument("--data", choices=["procedural", "dir"],
                   default="procedural")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--init-from", default=None,
                   help="previous-stage checkpoint (handoff)")
    p.add_argument("--resume", default=None,
                   help="exact-resume checkpoint path, or 'auto'")
    p.add_argument("--batch", type=int, default=1,
                   help="objects per micro-batch (1 object = 1 tile)")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"],
                   default="auto")
    p.add_argument("--small", action="store_true",
                   help="tiny CPU-smoke config (64px)")
    p.add_argument("--px", type=int, default=None,
                   help="view px override (must divide by 8)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=0,
                   help="held-out PSNR every N steps (0 = end only)")
    p.add_argument("--max-minutes", type=float, default=0,
                   help="pool session budget; save + stop-and-gate at limit")
    p.add_argument("--kl-beta", type=float, default=1e-6)
    p.add_argument("--ref-drop", type=float, default=0.1)
    p.add_argument("--colour-weight", type=float, default=1.0)
    p.add_argument("--normal-weight", type=float, default=1.0)
    p.add_argument("--distill-delta", type=int, default=100)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-ckpt", action="store_true",
                   help="gradient checkpointing (T4 memory saver, slower)")
    p.add_argument("--export-int8", action="store_true",
                   help="stage 3: dynamic-int8 export of the student")
    p.add_argument("--ledger", default=None,
                   help="learning ledger path (default: learning.py env)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = SlushViewConfig.small() if args.small else SlushViewConfig()
    if args.px:
        cfg.view_px = args.px
    assert cfg.view_px % 8 == 0
    model = SlushViewModel(cfg).to(device)
    model.unet.grad_ckpt = args.grad_ckpt
    counts = param_counts(model)
    print(f"stage {args.stage} on {device} "
          f"({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})"
          f" params " + " ".join(f"{k}={v/1e6:.1f}M"
                                 for k, v in counts.items()))

    teacher = None
    if args.stage == 3:
        if not args.init_from and not args.resume:
            raise SystemExit("stage 3 needs --init-from <stage2 ckpt> "
                             "(teacher = student init)")
        teacher = copy.deepcopy(model).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
    if args.init_from:
        load_weights(model, args.init_from, "init-from")
        if teacher is not None:
            load_weights(teacher, args.init_from, "teacher")
    if args.stage in (1, 2, 3):
        for p_ in model.vae.parameters():
            p_.requires_grad_(False)
        print("VAE frozen")

    data = (ProceduralData(cfg.view_px, args.seed) if args.data == "procedural"
            else DirData(args.data_dir, cfg.view_px, args.seed))
    if args.data == "dir" and not args.data_dir:
        raise SystemExit("--data dir needs --data-dir")

    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    lr = args.lr or STAGE_LR[args.stage]
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999),
                            weight_decay=0.01)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)

    precision = args.precision
    if precision == "auto":
        precision = ("bf16" if device == "cuda"
                     and torch.cuda.is_bf16_supported() else
                     "fp16" if device == "cuda" else "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    print(f"precision {precision} lr {lr} batch {args.batch} "
          f"accum {args.accum} (effective {args.batch * args.accum} objects)")

    start_step = 0
    if args.resume:
        path = (os.path.join(args.out, "last.pt") if args.resume == "auto"
                else args.resume)
        ckpt = load_weights(model, path, "resume")
        if ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
        if ckpt.get("optimizer"):
            opt.load_state_dict(ckpt["optimizer"])
        else:
            print("lean checkpoint: fresh optimizer (weights/step exact)")
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        if ckpt.get("torch_rng") is not None:
            torch.set_rng_state(ckpt["torch_rng"])
        print(f"resumed at step {start_step}")

    def lr_at(step):
        if step < args.warmup:
            return lr * (step + 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1))))

    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    step, last_batch, last_loss = start_step, None, float("nan")
    model.train()
    while step < args.steps:
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print(f"STOP-AND-GATE: max-minutes {args.max_minutes} reached "
                  f"at step {step}/{args.steps}; checkpointing for handoff")
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        accum_info, accum_loss = {}, 0.0
        for micro in range(args.accum):
            base = (step * args.accum + micro) * args.batch
            idx = [base + i for i in range(args.batch)]
            batch = {k: v.to(device) for k, v in data.batch(idx).items()}
            last_batch = batch
            with torch.autocast(device, dtype={"bf16": torch.bfloat16,
                                               "fp16": torch.float16,
                                               "fp32": torch.float32}[precision],
                                enabled=(precision != "fp32")):
                if args.stage == 0:
                    loss, info = stage0_loss(model, batch, args)
                elif args.stage in (1, 2):
                    loss, info = stage12_loss(model, batch, args, args.stage)
                else:
                    loss, info = stage3_loss(model, teacher, ema, batch, args)
            scaler.scale(loss / args.accum).backward()
            accum_loss += loss.item() / args.accum
            for k, v in info.items():
                accum_info[k] = accum_info.get(k, 0) + v / args.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():                     # EMA of trainable only
            msd, esd = model.state_dict(), ema.state_dict()
            for k, v in msd.items():
                if v.dtype.is_floating_point:
                    esd[k].mul_(args.ema_decay).add_(
                        v.detach(), alpha=1 - args.ema_decay)
                else:
                    esd[k].copy_(v)
        step += 1
        last_loss = accum_loss
        if step % args.log_every == 0 or step == start_step + 1:
            extra = " ".join(f"{k}={v:.4f}" for k, v in accum_info.items())
            print(f"step {step}/{args.steps} loss {accum_loss:.4f} {extra} "
                  f"lr {opt.param_groups[0]['lr']:.2e} "
                  f"{(time.time() - t_start) / 60:.1f}min", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            print(f"  heldout PSNR {evaluate(model, data, args, args.stage, device):.2f} dB")
        if step % args.save_every == 0:
            sha = save_checkpoint(os.path.join(args.out, "last.pt"), model,
                                  ema, opt, step, args.stage, args, scaler)
            save_checkpoint(os.path.join(args.out, f"step-{step}.pt"), model,
                            ema, opt, step, args.stage, args, scaler,
                            lean=True)
            print(f"  checkpoint step {step} sha256 {sha[:12]}")

    psnr = evaluate(ema, data, args, args.stage, device)
    print(f"heldout PSNR (EMA) {psnr:.2f} dB "
          f"({'vae recon' if args.stage == 0 else 'one-step x0 @t250 proxy'})")
    last = os.path.join(args.out, "last.pt")
    sha = save_checkpoint(last, model, ema, opt, step, args.stage, args,
                          scaler)
    print(f"final checkpoint {last} step {step} sha256 {sha}")
    if last_batch is not None:
        log_ledger_card(args, last_batch, args.stage, step, last_loss,
                        last, sha, psnr)
    if args.stage == 3 and args.export_int8:
        student = copy.deepcopy(ema).cpu().eval()
        q = torch.quantization.quantize_dynamic(
            student, {torch.nn.Linear}, dtype=torch.qint8)
        qpath = os.path.join(args.out, "student-int8.pt")
        torch.save({"format": "slushview-student-int8-v1",
                    "config": cfg.to_dict(), "model": q.state_dict(),
                    "note": "dynamic int8 Linear only; convs fp32 — "
                            "full int8 needs PTQ calibration, not claimed"},
                   qpath)
        print(f"int8 student export {qpath} "
              f"({os.path.getsize(qpath) / 1e6:.0f}MB, Linear-only int8)")
    print(f"STOP-AND-GATE: stage {args.stage} run ended at step {step}. "
          "Do not auto-advance: check held-out PSNR + sample sheet vs "
          "Wonder3D/Zero123++ tile, then a human sets the next stage. "
          f"Handoff: --init-from {last} (next stage) or --resume auto "
          "(same stage, next pool worker).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
