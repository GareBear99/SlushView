"""Train SlushView proof on our own procedural renders, evaluate
held-out vs copy-front baseline, save weights + proof report."""
import json, os, time
import numpy as np
from PIL import Image
from .config import VIEWS
from .render import make_sample
from .model import SlushViewProof, psnr, _down

def dataset(n, seed):
    rng = np.random.default_rng(seed)
    return [make_sample(rng) for _ in range(n)]

def evaluate(model, samples):
    rows = {}
    for v in VIEWS:
        az = v["azimuth"]
        if az == 0:
            continue
        p, base = [], []
        for s in samples:
            truth = _down(s["views"][az]["colour"])
            p.append(psnr(model.predict(s["front"], az), truth))
            base.append(psnr(_down(s["front"]), truth))
        rows[str(az)] = {"psnr": round(float(np.mean(p)), 2),
                         "copy_front_psnr": round(float(np.mean(base)), 2)}
    return rows

def main(outdir="slushview-proof", n_train=240, n_test=40, epochs=60):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    train, test = dataset(n_train, 7), dataset(n_test, 99)
    model = SlushViewProof()
    before = evaluate(model, test)
    rng = np.random.default_rng(0)
    azs = [v["azimuth"] for v in VIEWS if v["azimuth"] != 0]
    losses = []
    for ep in range(epochs):
        fronts, aa, targets = [], [], []
        for s in train:
            az = int(rng.choice(azs))
            fronts.append(s["front"]); aa.append(az)
            targets.append(s["views"][az]["colour"])
        losses.append(model.train_batch(fronts, aa, targets))
    after = evaluate(model, test)
    weights = os.path.join(outdir, "slushview-proof-weights.npz")
    model.save(weights)
    # contact sheet: front + predicted/true back for 4 held-out objects
    sheet = Image.new("RGB", (64*3, 64*4), "white")
    for i, s in enumerate(test[:4]):
        for j, img in enumerate([s["front"],
                                 model.predict(s["front"], 180),
                                 _down(s["views"][180]["colour"])]):
            im = Image.fromarray((np.clip(img, 0, 1)*255)
                                 .astype(np.uint8)).resize((64, 64),
                                                           Image.NEAREST)
            sheet.paste(im, (j*64, i*64))
    sheet.save(os.path.join(outdir, "proof-sheet-front-predback-trueback.png"))
    report = {"model": "slushview-v0 proof (numpy MLP, not diffusion)",
              "data": "own procedural renders only",
              "n_train_objects": n_train, "n_test_objects": n_test,
              "epochs": epochs, "loss_first": round(losses[0], 5),
              "loss_last": round(losses[-1], 5),
              "held_out_before": before, "held_out_after": after,
              "mean_psnr_after": round(float(np.mean(
                  [r["psnr"] for r in after.values()])), 2),
              "mean_copy_front_psnr": round(float(np.mean(
                  [r["copy_front_psnr"] for r in after.values()])), 2),
              "weights": weights, "seconds": round(time.time()-t0, 1),
              "commercial_ok": True}
    json.dump(report, open(os.path.join(outdir, "proof-report.json"),
                           "w"), indent=2)
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    main()
