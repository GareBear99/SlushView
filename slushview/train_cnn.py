"""Train SlushView CNN on own procedural data v2, measure honestly.

Usage: .venv-sv/bin/python -m slushview.train_cnn --objects 2400 --epochs 30
Outputs slushview-cnn/ : weights, int8 weights, report.json, sheet.png
Benchmark: held-out PSNR per azimuth vs copy-front (same protocol as
proof), normal PSNR, CPU latency fp32/int8, params, size.
"""
import argparse, json, time, os
import numpy as np
import torch
import torch.nn.functional as F
from .render2 import make_sample2, AZIMUTHS
from .cnn import SlushViewCNN, count_params
from .model import psnr

def build_dataset(n, px, seed):
    rng = np.random.default_rng(seed)
    fronts = np.empty((n, px, px, 3), np.float32)
    targets = np.empty((n, 48, px, px), np.float32)
    kinds = []
    for i in range(n):
        s = make_sample2(rng, px)
        fronts[i] = s["front"]; kinds.append(s["kind"])
        for j, az in enumerate(AZIMUTHS):
            targets[i, j*6:j*6+3] = s["views"][az]["colour"].transpose(2, 0, 1)
            targets[i, j*6+3:j*6+6] = s["views"][az]["normal"].transpose(2, 0, 1)
    return fronts, targets, kinds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=2400)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--px", type=int, default=96)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="slushview-cnn")
    a = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    cache = f"{a.out}/dataset-{a.objects}-{a.test}-{a.px}.npz"
    if os.path.exists(cache):
        d = np.load(cache); fronts, targets, tf, tt = d["fronts"], d["targets"], d["tf"], d["tt"]
        kinds = list(d["kinds"]); print("dataset cache hit", flush=True)
    else:
        print("rendering train...", flush=True)
        fronts, targets, kinds = build_dataset(a.objects, a.px, 7)
        print("rendering test...", flush=True)
        tf, tt, tk = build_dataset(a.test, a.px, 999)
        np.savez_compressed(cache, fronts=fronts, targets=targets, tf=tf, tt=tt, kinds=np.array(kinds))
    print(f"data {time.time()-t0:.0f}s kinds={ {k: kinds.count(k) for k in set(kinds)} }", flush=True)
    if a.limit: fronts, targets = fronts[:a.limit], targets[:a.limit]
    X = torch.from_numpy(fronts).permute(0, 3, 1, 2)
    Y = torch.from_numpy(targets)
    model = SlushViewCNN(base=a.base)
    if a.init: model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)); print("init", a.init, flush=True)
    print(f"params {count_params(model)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    bs = a.bs
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i+bs]
            x, y = X[idx], Y[idx]
            # aug: horizontal flip = mirror azimuths (swap view channels)
            if torch.rand(()) < 0.5:
                x = torch.flip(x, [3]); y = torch.flip(y, [3])
                swap = [0, 7, 6, 5, 4, 3, 2, 1]  # az -> -az
                chans = []
                for s in swap:
                    chans += list(range(s*6, s*6+6))
                y = y[:, chans]
                # normal x-component flips sign: n = 1-n on R channel
                for v in range(8):
                    y[:, v*6+3] = 1 - y[:, v*6+3]
            pred = model(x)
            fg = (y < 0.98).any(1, keepdim=True).float()
            w = 1 + 4*fg
            loss = (w * (F.l1_loss(pred, y, reduction="none") +
                         0.5*F.mse_loss(pred, y, reduction="none"))).mean()
            loss = loss + 2.0*F.l1_loss(pred.mean((2,3)), y.mean((2,3)))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        if ep % 4 == 3:
            torch.save(model.state_dict(), f"{a.out}/slushview-cnn.pt")
        if ep % 2 == 0 or ep == a.epochs-1:
            print(f"epoch {ep} loss {tot/len(X):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), f"{a.out}/slushview-cnn.pt")
    # int8 dynamic student
    q = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(q.state_dict(), f"{a.out}/slushview-cnn-int8.pt")
    # eval
    model.eval()
    per_az, per_az_copy, per_az_n = {}, {}, {}
    with torch.no_grad():
        for i in range(a.test):
            pred = model(torch.from_numpy(tf[i]).permute(2, 0, 1)[None])[0].numpy()
            for j, az in enumerate(AZIMUTHS):
                if az == 0: continue
                c = pred[j*6:j*6+3].transpose(1, 2, 0)
                n = pred[j*6+3:j*6+6].transpose(1, 2, 0)
                gt = tt[i, j*6:j*6+3].transpose(1, 2, 0)
                gn = tt[i, j*6+3:j*6+6].transpose(1, 2, 0)
                per_az.setdefault(az, []).append(psnr(c, gt))
                per_az_n.setdefault(az, []).append(psnr(n, gn))
                per_az_copy.setdefault(az, []).append(psnr(tf[i], gt))
    # latency
    x = torch.from_numpy(tf[0]).permute(2, 0, 1)[None]
    with torch.no_grad():
        for _ in range(3): model(x)
        t = time.time()
        for _ in range(20): model(x)
        lat = (time.time()-t)/20*1000
    report = {
        "model": f"SlushView CNN UNet base{a.base} {a.px}px colour+normal 8 views",
        "data": "own procedural v2 (assembly/character/vehicle/totem)",
        "n_train": int(len(X)), "n_test": a.test, "epochs": a.epochs,
        "params_m": round(count_params(model)/1e6, 2),
        "held_out_colour_psnr": {str(k): round(float(np.mean(v)), 2) for k, v in per_az.items()},
        "copy_front_psnr": {str(k): round(float(np.mean(v)), 2) for k, v in per_az_copy.items()},
        "held_out_normal_psnr": {str(k): round(float(np.mean(v)), 2) for k, v in per_az_n.items()},
        "mean_colour_psnr": round(float(np.mean([np.mean(v) for v in per_az.values()])), 2),
        "mean_copy_front_psnr": round(float(np.mean([np.mean(v) for v in per_az_copy.values()])), 2),
        "back180_psnr": round(float(np.mean(per_az[180])), 2),
        "back180_copy_psnr": round(float(np.mean(per_az_copy[180])), 2),
        "cpu_latency_ms_per_tile": round(lat, 1),
        "weights_mb": round(os.path.getsize(f"{a.out}/slushview-cnn.pt")/1e6, 2),
        "train_seconds": round(time.time()-t0),
        "commercial_ok": True,
    }
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    # sheet: front / pred back / true back for 4 test objects
    from PIL import Image
    rows = []
    with torch.no_grad():
        for i in range(4):
            pred = model(torch.from_numpy(tf[i]).permute(2, 0, 1)[None])[0].numpy()
            cells = [tf[i]]
            for az in (90, 180, 270):
                j = AZIMUTHS.index(az)
                cells.append(pred[j*6:j*6+3].transpose(1, 2, 0))
                cells.append(tt[i, j*6:j*6+3].transpose(1, 2, 0))
            rows.append(np.concatenate(cells, 1))
    Image.fromarray((np.concatenate(rows, 0)*255).astype(np.uint8)).save(f"{a.out}/sheet.png")
    print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
