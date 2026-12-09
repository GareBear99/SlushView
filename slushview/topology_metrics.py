"""Topology-relevant view metrics for SlushView-Human (Printara-quality framing).

Dense topology is DOWNSTREAM (slushai2 presets: draft 300k tris/2K tex,
print_ready 2M/8K, print_ready_max 5M/8K; texture is a separate pass).
What the view model owes that stage is evidence quality: silhouette
agreement (visual-hull input), normal direction accuracy (surface
reconstruction input), and cross-view consistency. Colour PSNR alone
does not measure any of those. This measures them, old 64px weights
vs new 96px weights, on the untouched 40-variant test set at 96px.
NCO 'instant dense topology' mathematics: no definition/spec found in
workspace or memory as of 2026-12-09; nothing here implements or
claims it. It would slot in at the remesh/reconstruction stage
(slushai2/mesh.py), not in view training.
"""
import json
import numpy as np, torch
from .cnn import SlushViewCNN
from .train_human_96 import load, AZ

def metrics(model, tf, tt):
    model.eval(); iou, ang, cons = {}, {}, []
    with torch.no_grad():
        for i in range(len(tf)):
            p = model(torch.from_numpy(tf[i]).permute(2, 0, 1)[None])[0].numpy()
            masks = []
            for j, az in enumerate(AZ):
                pc = p[j*6:j*6+3].transpose(1, 2, 0)
                gt = tt[i, j*6:j*6+3].transpose(1, 2, 0)
                pm, gm = (pc < 0.98).any(2), (gt < 0.98).any(2)
                masks.append(pm)
                if az:
                    iou.setdefault(az, []).append(
                        (pm & gm).sum() / max((pm | gm).sum(), 1))
                    pn = p[j*6+3:j*6+6].transpose(1, 2, 0) * 2 - 1
                    gn = tt[i, j*6+3:j*6+6].transpose(1, 2, 0) * 2 - 1
                    fg = gm & pm
                    if fg.sum():
                        cos = (pn[fg] * gn[fg]).sum(1) / (
                            np.linalg.norm(pn[fg], axis=1) *
                            np.linalg.norm(gn[fg], axis=1) + 1e-8)
                        ang.setdefault(az, []).append(
                            float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()))
            # opposite-view silhouette width consistency (90 vs 270, 0 vs 180)
            for a, b in ((0, 4), (2, 6)):
                wa, wb = masks[a].sum(0).astype(bool).sum(), masks[b].sum(0).astype(bool).sum()
                cons.append(abs(wa - wb) / max(wa, wb, 1))
    f = lambda d: {str(k): round(float(np.mean(v)), 3) for k, v in d.items()}
    return {"silhouette_iou_per_az": f(iou),
            "mean_silhouette_iou": round(float(np.mean(
                [np.mean(v) for v in iou.values()])), 3),
            "normal_mean_angular_error_deg_per_az":
                {k: round(v, 1) for k, v in f(ang).items()},
            "mean_normal_angular_error_deg": round(float(np.mean(
                [np.mean(v) for v in ang.values()])), 1),
            "opposite_view_width_mismatch_frac": round(float(np.mean(cons)), 3)}

if __name__ == "__main__":
    torch.set_num_threads(4)
    tf, tt = load("slushview-human/test", 96)
    out = {}
    for name, path in (("old64_weights_at_96", "slushview-human/slushview-human.pt"),
                       ("new96_weights", "slushview-human-96/slushview-human-96.pt")):
        m = SlushViewCNN(base=24)
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        out[name] = metrics(m, tf, tt)
    out["downstream"] = {
        "dense_topology_stage": "slushai2/mesh.py remesh + presets.py tiers "
            "(draft 300k/print_ready 2M/max 5M tris); views+normals are its evidence",
        "texture": "separate pass (2K/8K tiers, slushai2/texture.py); "
            "96px colour head is NOT the texture and must not be upscaled as one",
        "nco_instant_dense_topology": "no spec/definition found in workspace/memory "
            "2026-12-09; not implemented, not claimed; slots into remesh stage when defined",
        "printara_gap_honest": "Printara quality = hosted multi-pass generator + "
            "dense remesh + separate 8K texture + watertight print-prep + curation. "
            "SlushView-Human 96px improves view evidence only; it does not close "
            "the generator/topology/texture gap by itself."}
    json.dump(out, open("slushview-human-96/topology-metrics.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
