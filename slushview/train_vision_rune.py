"""SlushView + Vision Rune VR001: human fine-tune with rune binding.

Same protocol as train_human.py (init slushview-cnn.pt, 135 train /
40 held-out own our-human renders, 64px, 40 epochs) plus VR001:
per-view cog/eye weights, chord-delta consistency loss on
(az045,az180)+(az135,az315), then bind/verify gate tests and an
avatar-tile test. Baseline human: mean 20.24, back180 19.20.
Usage: .venv-sv/bin/python -m slushview.train_vision_rune
"""
import os, json, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from .cnn import SlushViewCNN, count_params
from .train_human import load, evaluate, AZ
from . import vision_rune as vr

OUT = "slushview-vision-rune"
SWAP = [0, 7, 6, 5, 4, 3, 2, 1]  # horizontal flip azimuth remap


def channel_weights(flip=False):
    w = vr.view_weights()
    order = [AZ[s] for s in SWAP] if flip else AZ
    chans = []
    for az in order:
        chans += [w[az]] * 6
    return torch.tensor(chans, dtype=torch.float32)


def chord_pairs(flip=False):
    pairs = []
    for a, b in vr.CHORD_AZ:
        ia, ib = AZ.index(a), AZ.index(b)
        if flip:
            ia, ib = SWAP.index(ia), SWAP.index(ib)
        pairs.append((ia, ib))
    return pairs


def chord_delta(y, ia, ib):
    """Foreground mean colour + coverage of view ia minus ib."""
    def stats(v):
        c = y[:, v * 6:v * 6 + 3]
        fg = (c < 0.98).any(1, keepdim=True).float()
        mean = (c * fg).sum((2, 3)) / fg.sum((2, 3)).clamp(min=1)
        return torch.cat([mean, fg.mean((2, 3))], 1)
    return stats(ia) - stats(ib)


def main():
    torch.set_num_threads(4); torch.manual_seed(7); t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    fronts, targets = load("slushview-human/train")
    tf, tt = load("slushview-human/test")
    print("train", len(fronts), "test", len(tf), flush=True)
    print("token", vr.CANONICAL, "weights", vr.view_weights(),
          "chords_az", vr.CHORD_AZ, "eye", vr.EYE_AZ, flush=True)
    model = SlushViewCNN(base=24)
    model.load_state_dict(torch.load(
        "slushview-cnn/slushview-cnn.pt", map_location="cpu",
        weights_only=True))
    before = evaluate(model, tf, tt); print("before", before, flush=True)
    X = torch.from_numpy(fronts).permute(0, 3, 1, 2)
    Y = torch.from_numpy(targets)
    epochs = 40
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), 16):
            idx = perm[i:i + 16]; x, y = X[idx], Y[idx]
            flip = bool(torch.rand(()) < 0.5)
            if flip:
                x = torch.flip(x, [3]); y = torch.flip(y, [3])
                chans = []
                for s in SWAP:
                    chans += list(range(s * 6, s * 6 + 6))
                y = y[:, chans]
                for v in range(8):
                    y[:, v * 6 + 3] = 1 - y[:, v * 6 + 3]
            pred = model(x)
            fg = (y < 0.98).any(1, keepdim=True).float()
            w = (1 + 6 * fg) * channel_weights(flip)[None, :, None, None]
            loss = (w * (F.l1_loss(pred, y, reduction="none")
                         + 0.5 * F.mse_loss(pred, y,
                                            reduction="none"))).mean()
            loss = loss + 2.0 * F.l1_loss(pred.mean((2, 3)),
                                          y.mean((2, 3)))
            for ia, ib in chord_pairs(flip):
                loss = loss + 0.2 * F.l1_loss(chord_delta(pred, ia, ib),
                                              chord_delta(y, ia, ib))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"epoch {ep} loss {tot/len(X):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), f"{OUT}/slushview-vision-rune.pt")
    after = evaluate(model, tf, tt); print("after", after, flush=True)

    # sheet: 4 held-out front/pred90/true90/pred180/true180/pred270/true270
    rows = []; model.eval()
    with torch.no_grad():
        for i in range(min(4, len(tf))):
            p = model(torch.from_numpy(tf[i]).permute(2, 0, 1)[None])[0].numpy()
            cells = [tf[i]]
            for az in (90, 180, 270):
                j = AZ.index(az)
                cells.append(p[j * 6:j * 6 + 3].transpose(1, 2, 0))
                cells.append(tt[i, j * 6:j * 6 + 3].transpose(1, 2, 0))
            rows.append(np.concatenate(cells, 1))
    sheet = np.concatenate(rows, 0)
    Image.fromarray((sheet * 255).astype(np.uint8)).resize(
        (sheet.shape[1] * 3, sheet.shape[0] * 3),
        Image.NEAREST).save(f"{OUT}/sheet.png")

    # avatar tile test: same front as Zero123++ tile / human avatar-test
    front_path = "slushview-human/avatar-test/front.png"
    front = np.asarray(Image.open(front_path).convert("RGB")
                       .resize((64, 64))) / 255.
    with torch.no_grad():
        p = model(torch.from_numpy(front.astype(np.float32))
                  .permute(2, 0, 1)[None])[0].numpy()
    views, cells = {}, []
    for j, az in enumerate(AZ):
        c = p[j * 6:j * 6 + 3].transpose(1, 2, 0)
        views[az] = (c * 255).astype(np.uint8)
        cells.append(c)
        Image.fromarray(views[az]).resize((256, 256)).save(
            f"{OUT}/avatar_view_az{az:03d}.png")
    strip = np.concatenate(cells, 1)
    Image.fromarray((strip * 255).astype(np.uint8)).resize(
        (strip.shape[1] * 2, strip.shape[0] * 2),
        Image.NEAREST).save(f"{OUT}/avatar-strip.png")

    # VR001 gate: bind, verify, tamper cases (archive-style)
    manifest = vr.bind_views(views)
    swapped = dict(views); swapped[45], swapped[180] = views[180], views[45]
    eye_gone = {k: v for k, v in views.items() if k not in vr.EYE_AZ}
    gate = {
        "canonical_decode": vr.decode(vr.CANONICAL),
        "bind_state": manifest["state"], "root": manifest.get("root"),
        "verify_exact": vr.verify(manifest, views),
        "tamper_cog_C1_fill": vr.decode(
            vr.CANONICAL.replace("COGS=1011001", "COGS=1111001")),
        "tamper_eye_removed": vr.decode(
            vr.CANONICAL.replace("EYE=56", "EYE=00")),
        "swapped_chord_views": vr.verify(manifest, swapped),
        "eye_views_missing": vr.verify(manifest, eye_gone),
        "garbage_token": vr.decode("VR1|ORI=S|CENTER=0|COGS=0000000"
                                   "|CHORDS=12,34|EYE=00|CHK=FAIL"),
        "bind_bad_token": vr.bind_views(
            views, vr.CANONICAL.replace("COGS=1011001", "COGS=1111001")),
    }
    # avatar signals vs front (grey flaw check)
    def sat(a):
        a = a.astype(float) / 255.
        return float((a.max(2) - a.min(2)).mean())
    front_full = np.asarray(Image.open(front_path).convert("RGB"))
    avatar = {"front_saturation": round(sat(front_full), 4),
              "view_saturation_mean": round(float(np.mean(
                  [sat(views[az]) for az in AZ])), 4),
              "gate": gate}
    report = {
        "model": "SlushView CNN base24 + Vision Rune VR001 binding, "
                 "human fine-tune (own our-human renders)",
        "token": vr.CANONICAL, "view_weights": vr.view_weights(),
        "chords_az": vr.CHORD_AZ, "eye_azimuths": list(vr.EYE_AZ),
        "n_train": int(len(fronts)), "n_test_held_out": int(len(tf)),
        "epochs": epochs, "params_m": round(count_params(model) / 1e6, 2),
        "before_finetune": before, "after_finetune": after,
        "baseline_human_no_rune": {"mean_colour_psnr": 20.24,
                                   "back180_psnr": 19.20},
        "avatar": avatar, "train_seconds": round(time.time() - t0),
        "commercial_ok": True,
        "note": "Held-out = unseen variants of same human. VR001 is "
                "deterministic binding/gating, not clairvoyance."}
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
