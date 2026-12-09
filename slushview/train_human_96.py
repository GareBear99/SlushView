"""SlushView-Human @ native 96px (audit 2026-12-09).

Audit finding: renders are 96px (render_human_dataset.py) but
train_human.py downscaled to 64px, discarding 56% of pixels.
This trains at native 96px, init from the 64px human weights
(fully-conv UNet, resolution-agnostic), with:
  - 120/15 train/val split of the 135 train variants (val selects
    best EMA checkpoint; the 40-variant test set is untouched
    until final measurement)
  - EMA weights, flip + roll-translate augmentation
    applied identically to front + all 8 colour/normal views
  - gradient (edge) loss term for sharpness at higher res
Outputs slushview-human-96/{weights,report.json,sheet.png,
correct-human-sheet.png}. Correct-human check uses
proof/correct-human-views (256px views of our-human.blend).
Usage: .venv-sv/bin/python -m slushview.train_human_96 [epochs]
"""
import os, json, time, sys, hashlib, copy
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from .cnn import SlushViewCNN, count_params
from .model import psnr

AZ = list(range(0, 360, 45)); PX = 96; OUT = "slushview-human-96"
torch.manual_seed(7); np.random.seed(7)

def load(d, px):
    idx = sorted({int(f[:4]) for f in os.listdir(d)
                  if f.endswith(".png") and "normal" not in f})
    idx = [i for i in idx if all(
        os.path.exists(f"{d}/{i:04d}_az{az:03d}.png") and
        os.path.exists(f"{d}/{i:04d}_az{az:03d}_normal0001.png") for az in AZ)]
    fronts = np.empty((len(idx), px, px, 3), np.float32)
    targets = np.empty((len(idx), 48, px, px), np.float32)
    for k, i in enumerate(idx):
        for j, az in enumerate(AZ):
            c = np.asarray(Image.open(f"{d}/{i:04d}_az{az:03d}.png")
                           .convert("RGB").resize((px, px), Image.LANCZOS)) / 255.
            n = np.asarray(Image.open(f"{d}/{i:04d}_az{az:03d}_normal0001.png")
                           .convert("RGB").resize((px, px), Image.LANCZOS)) / 255.
            if az == 0: fronts[k] = c
            targets[k, j*6:j*6+3] = c.transpose(2, 0, 1)
            targets[k, j*6+3:j*6+6] = n.transpose(2, 0, 1)
    return fronts, targets

def evaluate(model, tf, tt):
    model.eval(); per, copyf, pern = {}, {}, {}
    with torch.no_grad():
        for i in range(len(tf)):
            p = model(torch.from_numpy(tf[i]).permute(2, 0, 1)[None])[0].numpy()
            for j, az in enumerate(AZ):
                if az == 0: continue
                gt = tt[i, j*6:j*6+3].transpose(1, 2, 0)
                gn = tt[i, j*6+3:j*6+6].transpose(1, 2, 0)
                per.setdefault(az, []).append(psnr(p[j*6:j*6+3].transpose(1, 2, 0), gt))
                pern.setdefault(az, []).append(psnr(p[j*6+3:j*6+6].transpose(1, 2, 0), gn))
                copyf.setdefault(az, []).append(psnr(tf[i], gt))
    f = lambda d: {str(k): round(float(np.mean(v)), 2) for k, v in d.items()}
    return {"colour_psnr": f(per), "copy_front_psnr": f(copyf), "normal_psnr": f(pern),
            "mean_colour_psnr": round(float(np.mean([np.mean(v) for v in per.values()])), 2),
            "mean_normal_psnr": round(float(np.mean([np.mean(v) for v in pern.values()])), 2),
            "mean_copy_front_psnr": round(float(np.mean([np.mean(v) for v in copyf.values()])), 2),
            "back180_psnr": round(float(np.mean(per[180])), 2)}

def predict(model, front):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(front).permute(2, 0, 1)[None])[0].numpy()

def main():
    torch.set_num_threads(4); t0 = time.time()
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    os.makedirs(OUT, exist_ok=True)
    fronts, targets = load("slushview-human/train", PX)
    tf, tt = load("slushview-human/test", PX)
    tf64, tt64 = load("slushview-human/test", 64)
    rng = np.random.default_rng(7); perm = rng.permutation(len(fronts))
    val_i, tr_i = perm[:15], perm[15:]
    print(f"train {len(tr_i)} val {len(val_i)} test {len(tf)} px {PX}", flush=True)

    old = SlushViewCNN(base=24)
    old.load_state_dict(torch.load("slushview-human/slushview-human.pt",
                                   map_location="cpu", weights_only=True))
    res = {"old64_weights_at_64px_test": evaluate(old, tf64, tt64),
           "old64_weights_at_96px_test_zeroshot": evaluate(old, tf, tt)}
    print(json.dumps(res, indent=1), flush=True)

    model = SlushViewCNN(base=24)
    model.load_state_dict(copy.deepcopy(old.state_dict()))
    ema = copy.deepcopy(model)
    for p in ema.parameters(): p.requires_grad_(False)
    X = torch.from_numpy(fronts[tr_i]).permute(0, 3, 1, 2)
    Y = torch.from_numpy(targets[tr_i])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    swap = [0, 7, 6, 5, 4, 3, 2, 1]
    chans = [c for s in swap for c in range(s*6, s*6+6)]
    best = (-1, None, -1)
    for ep in range(epochs):
        model.train(); order = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), 16):
            idx = order[i:i+16]; x, y = X[idx].clone(), Y[idx].clone()
            if torch.rand(()) < 0.5:  # mirror: swap azimuths, flip normal-x
                x = torch.flip(x, [3]); y = torch.flip(y[:, chans], [3])
                for v in range(8): y[:, v*6+3] = 1 - y[:, v*6+3]
            dx,dy=int(torch.randint(-3,4,(1,))),int(torch.randint(-3,4,(1,)))
            if dx or dy: x=torch.roll(x,(dy,dx),(2,3)); y=torch.roll(y,(dy,dx),(2,3))
            pred = model(x)
            fg = (y < 0.98).any(1, keepdim=True).float(); w = 1 + 6 * fg
            loss = (w * (F.l1_loss(pred, y, reduction="none") +
                         0.5 * F.mse_loss(pred, y, reduction="none"))).mean()
            loss = loss + 2.0 * F.l1_loss(pred.mean((2, 3)), y.mean((2, 3)))
            loss = loss + 0.5 * (F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1],
                                           y[..., :, 1:] - y[..., :, :-1]) +
                                 F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :],
                                           y[..., 1:, :] - y[..., :-1, :]))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.99).add_(pm, alpha=0.01)
                for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
        sched.step()
        if ep % 2 == 1 or ep == epochs - 1:
            v = evaluate(ema, fronts[val_i], targets[val_i])["mean_colour_psnr"]
            print(f"ep {ep} loss {tot/len(X):.4f} val96 {v} {time.time()-t0:.0f}s", flush=True)
            if v > best[0]: best = (v, copy.deepcopy(ema.state_dict()), ep)
    print("best val", best[0], "ep", best[2], flush=True)
    model.load_state_dict(best[1])
    torch.save(best[1], f"{OUT}/slushview-human-96.pt")
    res["new96_test"] = evaluate(model, tf, tt)
    # new model output downscaled to 64 vs 64 GT (apples-to-apples vs old)
    down_f = np.stack([np.asarray(Image.fromarray((f*255).astype(np.uint8))
                        .resize((64, 64), Image.LANCZOS)) / 255. for f in tf]).astype(np.float32)
    # evaluate via 96 input, downscale preds: reuse evaluate on synthetic targets
    preds64 = []
    for i in range(len(tf)):
        p = predict(model, tf[i])
        cells = [np.asarray(Image.fromarray((p[j*6:j*6+3].transpose(1, 2, 0)*255)
                    .astype(np.uint8)).resize((64, 64), Image.LANCZOS)) / 255.
                 for j in range(8)]
        nrm = [np.asarray(Image.fromarray((p[j*6+3:j*6+6].transpose(1, 2, 0)*255)
                    .astype(np.uint8)).resize((64, 64), Image.LANCZOS)) / 255.
               for j in range(8)]
        t = np.empty((48, 64, 64), np.float32)
        for j in range(8):
            t[j*6:j*6+3] = cells[j].transpose(2, 0, 1)
            t[j*6+3:j*6+6] = nrm[j].transpose(2, 0, 1)
        preds64.append(t)
    per = {}
    for i in range(len(tf)):
        for j, az in enumerate(AZ):
            if az: per.setdefault(az, []).append(
                psnr(preds64[i][j*6:j*6+3].transpose(1, 2, 0),
                     tt64[i, j*6:j*6+3].transpose(1, 2, 0)))
    res["new96_downscaled_to_64_test_mean_colour_psnr"] = round(
        float(np.mean([np.mean(v) for v in per.values()])), 2)

    # correct human: proof/correct-human-views 256px -> 96, old vs new
    ch_f = np.asarray(Image.open("proof/correct-human-views/view_az000.png")
                      .convert("RGB").resize((PX, PX), Image.LANCZOS)) / 255.
    ch = {}
    for name, m in (("old64", old), ("new96", model)):
        p = predict(m, ch_f.astype(np.float32)); d = {}
        for j, az in enumerate(AZ):
            if not az: continue
            gt = np.asarray(Image.open(f"proof/correct-human-views/view_az{az:03d}.png")
                            .convert("RGB").resize((PX, PX), Image.LANCZOS)) / 255.
            d[str(az)] = round(float(psnr(p[j*6:j*6+3].transpose(1, 2, 0), gt)), 2)
        ch[name] = {"per_az": d, "mean": round(float(np.mean(list(d.values()))), 2)}
    res["correct_human_single_object_96px"] = ch

    # latency @96
    x = torch.from_numpy(tf[:1]).permute(0, 3, 1, 2)
    with torch.no_grad():
        for _ in range(3): model(x)
        t = time.time()
        for _ in range(20): model(x)
    lat = (time.time() - t) / 20 * 1000

    # sheets: held-out rows front/pred90/true90/pred180/true180/pred270/true270
    rows = []
    for i in range(4):
        p = predict(model, tf[i]); cells = [tf[i]]
        for az in (90, 180, 270):
            j = AZ.index(az)
            cells += [p[j*6:j*6+3].transpose(1, 2, 0), tt[i, j*6:j*6+3].transpose(1, 2, 0)]
        rows.append(np.concatenate(cells, 1))
    sheet = np.concatenate(rows, 0)
    Image.fromarray((np.clip(sheet, 0, 1)*255).astype(np.uint8)).resize(
        (sheet.shape[1]*2, sheet.shape[0]*2), Image.NEAREST).save(f"{OUT}/sheet.png")
    # correct-human sheet: front | pred 8 az (top) vs true 8 az (bottom), colour+normal
    p = predict(model, ch_f.astype(np.float32))
    top = [ch_f] + [p[j*6:j*6+3].transpose(1, 2, 0) for j in range(8)]
    bot = [ch_f] + [np.asarray(Image.open(f"proof/correct-human-views/view_az{az:03d}.png")
                    .convert("RGB").resize((PX, PX), Image.LANCZOS)) / 255. for az in AZ]
    nrm = [np.zeros_like(ch_f)] + [p[j*6+3:j*6+6].transpose(1, 2, 0) for j in range(8)]
    img = Image.fromarray((np.clip(np.concatenate(
        [np.concatenate(top, 1), np.concatenate(bot, 1), np.concatenate(nrm, 1)], 0),
        0, 1)*255).astype(np.uint8)).resize((9*PX*2, 3*PX*2), Image.NEAREST)
    d = ImageDraw.Draw(img)
    d.text((4, 4), "front | PRED az0..315 (96px)", fill=(255, 0, 0))
    d.text((4, 2*PX+4), "front | TRUE az0..315", fill=(255, 0, 0))
    d.text((4, 4*PX+4), "PRED normals", fill=(255, 0, 0))
    img.save(f"{OUT}/correct-human-sheet.png")

    report = {
        "audit": {
            "data": "slushview-human/{train:135,test:40} variants of our-human.blend, "
                    "8 az x colour+normal, Cycles 4spp CPU, nipples hidden, 96px native",
            "old_train_res": "64px (train_human.py PX=64 downscale of 96px renders)",
            "arch": "SlushViewCNN UNet base24, 1.89M params, front->8x(colour+normal)",
            "old_weights": "slushview-human/slushview-human.pt (7.3MB, 40ep, 264s)",
            "diffusion_433M": "torch_model.py/train_pool.py scaffold only, never pool-trained",
        },
        "this_run": {"px": PX, "epochs": epochs, "train_variants": int(len(tr_i)),
                     "val_variants": int(len(val_i)), "test_variants": int(len(tf)),
                     "init": "old 64px human weights", "best_val_epoch": int(best[2]),
                     "best_val_mean_colour_psnr": best[0],
                     "params_m": round(count_params(model)/1e6, 2),
                     "cpu_latency_ms_per_tile_96px": round(lat, 1),
                     "train_seconds": round(time.time()-t0),
                     "weights_sha256": hashlib.sha256(
                         open(f"{OUT}/slushview-human-96.pt", "rb").read()).hexdigest()},
        "results": res,
        "limits": "Same single human model; held-out = unseen pose/proportion/light/"
                  "hair combos, NOT unseen characters. 96px is native render res; "
                  "128/256px needs re-render (Blender) + retrain, not upscaling. "
                  "Correct-human sheet is 1 object, indicative only. Reference "
                  "human-droid-mtoon.png is EEVEE/MToon w/ floor+grey bg = domain "
                  "shift vs white-bg Cycles training data; not used as input here.",
    }
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
