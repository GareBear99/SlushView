"""SlushView benchmark harness: score any multi-view set vs its front.

Scores a directory of ``view_azNNN.png`` files (any model: Zero123++,
Wonder3D, SlushView) against the front reference it was synthesized
from, so models are compared on the SAME reference with the SAME
metrics. See BENCHMARK-2026-12-07.md for the match/beat criteria and
the same-reference protocol.

What it measures (all plain, reproducible signals; numpy + PIL only):

- Consistency controller verdict (fuse/hold): same signals and same
  thresholds as ``slushai2.multiview.consistency`` (left/right/back
  height ratio 0.55-1.8, coverage ratio 0.25-4.0, colour distance
  <= 0.45 vs front). Reimplemented here so SlushView stands alone in
  its own repo; tests/test_benchmark.py asserts verdict parity with
  the canonical controller on the real avatar sets. The controller is
  deliberately generous -- it catches a wrong object, not a wrong
  invented back (a garbage proof-sheet set and the grey proof blobs
  both fused). The stricter benchmark flags below exist for that.
- Per-view colour / proportion / coverage vs front: coverage,
  height/width fractions and ratios, aspect, centroid, mean subject
  colour, colour distance, subject saturation, detail (gradient
  energy) and detail ratio vs front.
- Set-level: azimuths present, exact cardinal coverage (90/180/270),
  exact-back presence and back off-by degrees, normal-map presence
  (``normal_azNNN.png``, Wonder3D / SlushView stage 2), inter-view
  diversity (mean pairwise PSNR / colour distance; near-duplicate
  pairs = view collapse), colour-drift and detail summaries.
- Ground truth (``--gt DIR`` with ``view_azNNN.png`` renders): PSNR
  (full-frame and subject-masked) and SSIM (11x11 uniform window,
  per-channel mean) per exact-azimuth match, plus the copy-front
  baseline for the same azimuth, so the delta over "just copy the
  front" is always visible (the synthetic proof: 18.86 vs 17.97).
  Azimuths without an exact GT match are reported unmatched, never
  silently compared against a neighbouring azimuth.
- Latency: synthesis seconds are reported only when supplied
  (``--latency-seconds`` / ``--latency LABEL=SECONDS``) or recorded
  in the set's ``multiview.json``; never invented. Benchmark scoring
  time is measured and reported separately.
- Front identity: SHA-256 of the front each set was scored against.
  Comparing sets whose front hashes differ prints a warning -- that
  is not a same-reference comparison.

CLI:
    python3 -m slushview.benchmark DIR [DIR ...] [options]
    python3 slushview/benchmark.py DIR --front front.png --gt gt_dir

Options:
    --front PATH     front reference (default: DIR/front.png)
    --gt DIR         ground-truth view dir (exact azimuth matches)
    --tile           split DIR/tile.png as a Zero123++ 3x2 tile in
                     memory when no view_azNNN.png files are present
                     (also automatic in that case)
    --label NAME     label for a single DIR (default: synthesis model
                     from multiview.json, else directory name)
    --latency-seconds S        synthesis latency for a single DIR
    --latency LABEL=S          synthesis latency per label/dir (repeat)
    --json           emit JSON instead of the human table
    --out PATH       also write the full JSON report to PATH

Exit codes: 0 = every set fused, 3 = at least one set held (mirrors
the pipeline MultiviewHold exit), 2 = usage / no views found.
Benchmark flags (collapse, low detail, colour drift) do not change
the exit code; they are evidence for the match/beat judgement, not a
second controller.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np
from PIL import Image

VIEW_RE = re.compile(r"^view_az(\d{3})\.png$")
NORMAL_RE = re.compile(r"^normal_az(\d{3})\.png$")
CARDINAL = {"front": 0, "right": 90, "back": 180, "left": 270}
# Zero123++ v1.2 fixed tile: 3 rows x 2 cols, row-major (multiview.py).
ZERO123PP_TILES = [
    {"azimuth": 30, "elevation": 20}, {"azimuth": 90, "elevation": -10},
    {"azimuth": 150, "elevation": 20}, {"azimuth": 210, "elevation": -10},
    {"azimuth": 270, "elevation": 20}, {"azimuth": 330, "elevation": -10},
]
# Controller thresholds, mirrored from slushai2.multiview.consistency.
HEIGHT_RATIO_RANGE = (0.55, 1.8)
COVERAGE_RATIO_RANGE = (0.25, 4.0)
COLOUR_DIST_MAX = 0.45
# Benchmark flag thresholds (stricter than the controller; see
# BENCHMARK-2026-12-07.md for rationale). Flags are warnings, not holds.
FLAG_COLOUR_DIST = 0.20        # mean subject colour drift vs front
FLAG_DETAIL_RATIO = 0.35       # median view detail vs front detail
FLAG_COLLAPSE_PSNR = 30.0      # pairwise PSNR above = near-duplicate
FLAG_HEIGHT_RATIO = (0.80, 1.25)


# ---------------------------------------------------------------- images
def _load_rgb(path_or_image):
    if isinstance(path_or_image, Image.Image):
        return path_or_image.convert("RGB")
    return Image.open(path_or_image).convert("RGB")


def _subject_mask(a):
    """Background = median corner colour (cleanup/controller style)."""
    corners = np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]])
    bg = np.median(corners, axis=0)
    mask = np.sqrt(((a - bg) ** 2).sum(axis=2)) > 40
    return mask, bg


def view_signals(path_or_image):
    """Per-view signals: coverage, proportions, colour, saturation,
    detail. Superset of slushai2.multiview.view_signals (same core
    fields, same background rule) plus saturation/detail."""
    im = _load_rgb(path_or_image)
    a = np.asarray(im).astype(np.int16)
    mask, bg = _subject_mask(a)
    sig = {"size": [im.width, im.height],
           "background_colour": [round(float(c), 1) for c in bg],
           "subject_pixels": int(mask.sum())}
    if mask.sum() < 50:
        sig["empty"] = True
        return sig
    ys, xs = np.where(mask)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    subj = a[mask].astype(np.float32)
    # Saturation: (max-min)/max per subject pixel, mean. Grey blobs ~0.
    mx, mn = subj.max(axis=1), subj.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0.0)
    # Detail: mean gradient magnitude over the subject bounding box,
    # normalised to [0, ~1.41] by /255. Flat/upscaled blobs score low.
    grey = a.astype(np.float32).mean(axis=2)
    gy, gx = np.gradient(grey)
    grad = np.sqrt(gx ** 2 + gy ** 2) / 255.0
    sig.update({
        "empty": False,
        "coverage": round(float(mask.mean()), 4),
        "height_frac": round(float(h / a.shape[0]), 4),
        "width_frac": round(float(w / a.shape[1]), 4),
        "aspect_h_w": round(float(h / max(w, 1)), 4),
        "centroid": [round(float(xs.mean() / a.shape[1]), 4),
                     round(float(ys.mean() / a.shape[0]), 4)],
        "mean_colour": [round(float(c), 1) for c in subj.mean(axis=0)],
        "colour_std": [round(float(c), 1) for c in subj.std(axis=0)],
        "mean_saturation": round(float(sat.mean()), 4),
        "detail_gradient": round(float(grad[mask].mean()), 4),
    })
    return sig


def psnr(a, b, mask=None):
    """PSNR in dB for float arrays in [0,1]. inf if identical."""
    diff = (a - b) ** 2
    mse = float(diff[mask].mean()) if mask is not None else float(diff.mean())
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def _box_filter(x, k=11):
    """Uniform kxk filter via cumulative sums (edge-clamped padding)."""
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="edge")
    c = xp.cumsum(axis=0).cumsum(axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    out = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])
    return out / float(k * k)


def ssim(a, b):
    """SSIM with an 11x11 uniform window, per-channel mean.
    a, b: float HxWx3 in [0,1], same shape. Identical images -> 1.0.
    (Uniform window instead of the original Gaussian; labelled
    ssim_uniform11 in reports so numbers are never passed off as
    canonical-Gaussian SSIM.)"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    scores = []
    for ch in range(a.shape[2]):
        # float64: float32 cumulative sums cancel catastrophically in
        # E[x^2]-E[x]^2 (identical 320px image scored 0.96, not 1.0).
        x = a[:, :, ch].astype(np.float64)
        y = b[:, :, ch].astype(np.float64)
        mx, my = _box_filter(x), _box_filter(y)
        vx = np.maximum(_box_filter(x * x) - mx ** 2, 0.0)
        vy = np.maximum(_box_filter(y * y) - my ** 2, 0.0)
        cov = _box_filter(x * y) - mx * my
        num = (2 * mx * my + c1) * (2 * cov + c2)
        den = (mx ** 2 + my ** 2 + c1) * (vx + vy + c2)
        scores.append(float((num / den).mean()))
    return float(np.mean(scores))


def _finite(x):
    """JSON-safe: inf -> None (identical), else rounded float."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), 4)


def _resized_float(im, size):
    return np.asarray(im.resize(size, Image.BILINEAR),
                      np.float32) / 255.0


# ---------------------------------------------------------------- scoring
def discover_views(view_dir):
    """{azimuth: path} for view_azNNN.png, {azimuth: path} normals."""
    views, normals = {}, {}
    for name in sorted(os.listdir(view_dir)):
        m = VIEW_RE.match(name)
        if m:
            views[int(m.group(1))] = os.path.join(view_dir, name)
        m = NORMAL_RE.match(name)
        if m:
            normals[int(m.group(1))] = os.path.join(view_dir, name)
    return views, normals


def split_tile_in_memory(tile_png):
    """Zero123++ 3x2 tile -> {azimuth: PIL.Image}. Raises ValueError
    if the tile is not a 3x2 grid (same rule as split_zero123pp_tile)."""
    im = Image.open(tile_png).convert("RGB")
    if im.width % 2 or im.height % 3:
        raise ValueError(f"tile {im.size} is not a 3x2 grid")
    w, h = im.width // 2, im.height // 3
    out = {}
    for i, cam in enumerate(ZERO123PP_TILES):
        r, c = divmod(i, 2)
        out[cam["azimuth"]] = im.crop((c * w, r * h, (c + 1) * w, (r + 1) * h))
    return out


def _cardinal_map(azimuths):
    out = {}
    for slot, az in CARDINAL.items():
        if not azimuths:
            out[slot] = None
            continue
        best = min(azimuths, key=lambda v: min(abs(v - az), 360 - abs(v - az)))
        off = min(abs(best - az), 360 - abs(best - az))
        out[slot] = {"azimuth": best, "exact": off == 0,
                     "off_by_degrees": off}
    return out


def consistency_verdict(front_sig, view_sigs):
    """Fuse/hold, mirroring slushai2.multiview.consistency exactly:
    left/right/back (nearest azimuth per slot) vs front on height
    ratio, coverage ratio, colour distance."""
    checks = []
    if front_sig.get("empty"):
        checks.append({"name": "front", "verdict": "conflict",
                       "detail": "front reference has no subject"})
    cardinal = _cardinal_map(sorted(view_sigs))
    for slot in ("left", "right", "back"):
        c = cardinal.get(slot)
        if not c:
            checks.append({"name": slot, "verdict": "conflict",
                           "detail": f"no {slot} view in set"})
            continue
        s = view_sigs[c["azimuth"]]
        if s.get("empty"):
            checks.append({"name": slot, "verdict": "conflict",
                           "detail": f"{slot} view (az{c['azimuth']:03d}) is empty"})
            continue
        hr = s["height_frac"] / max(front_sig["height_frac"], 1e-9)
        cr = s["coverage"] / max(front_sig["coverage"], 1e-9)
        cd = float(np.linalg.norm(np.array(s["mean_colour"]) -
                                  np.array(front_sig["mean_colour"]))) / 441.7
        bad = []
        if not HEIGHT_RATIO_RANGE[0] <= hr <= HEIGHT_RATIO_RANGE[1]:
            bad.append(f"height ratio {hr:.2f}")
        if not COVERAGE_RATIO_RANGE[0] <= cr <= COVERAGE_RATIO_RANGE[1]:
            bad.append(f"coverage ratio {cr:.2f}")
        if cd > COLOUR_DIST_MAX:
            bad.append(f"colour distance {cd:.2f}")
        if bad:
            checks.append({"name": slot, "verdict": "conflict",
                           "detail": f"{slot} disagrees with front: "
                                     + ", ".join(bad)})
        else:
            checks.append({"name": slot, "verdict": "agree",
                           "detail": f"{slot} height {hr:.2f}x coverage "
                                     f"{cr:.2f}x colour {cd:.2f}"
                                     + ("" if c["exact"] else
                                        f" (azimuth {c['azimuth']} approx, "
                                        f"off {c['off_by_degrees']}deg)")})
    conflict = any(c["verdict"] == "conflict" for c in checks)
    return {"action": "hold" if conflict else "fuse", "checks": checks,
            "thresholds": {"height_ratio": list(HEIGHT_RATIO_RANGE),
                           "coverage_ratio": list(COVERAGE_RATIO_RANGE),
                           "colour_distance_max": COLOUR_DIST_MAX},
            "intelligence": "minor controller only; no driving "
                            "intelligence claimed"}


def score_view_set(view_dir, front_path=None, gt_dir=None,
                   latency_seconds=None, label=None):
    """Score one view-set directory. Returns the full report dict."""
    t0 = time.perf_counter()
    view_dir = os.path.abspath(view_dir)
    front_path = front_path or os.path.join(view_dir, "front.png")
    if not os.path.exists(front_path):
        raise FileNotFoundError(f"no front reference at {front_path} "
                                "(pass --front)")
    views, normals = discover_views(view_dir)
    source = "view_files"
    tile_images = {}
    if not views:
        tile = os.path.join(view_dir, "tile.png")
        if os.path.exists(tile):
            tile_images = split_tile_in_memory(tile)
            source = "tile_split_in_memory"
    if not views and not tile_images:
        raise ValueError(f"no view_azNNN.png (or splittable tile.png) "
                         f"in {view_dir}")

    meta = {}
    meta_path = os.path.join(view_dir, "multiview.json")
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path))
        except (ValueError, OSError):
            meta = {}
    elevations = {v["azimuth"]: v.get("elevation")
                  for v in meta.get("views", []) if "azimuth" in v}
    if latency_seconds is None and isinstance(meta.get("seconds"),
                                              (int, float)):
        latency_seconds = float(meta["seconds"])
        latency_source = "multiview.json"
    elif latency_seconds is not None:
        latency_source = "supplied"
    else:
        latency_source = None

    front_im = _load_rgb(front_path)
    front_sig = view_signals(front_im)
    front_hash = hashlib.sha256(open(front_path, "rb").read()).hexdigest()

    azimuths = sorted(set(views) | set(tile_images))
    images, sigs = {}, {}
    for az in azimuths:
        im = tile_images[az] if az in tile_images else _load_rgb(views[az])
        images[az] = im
        sigs[az] = view_signals(im)

    # Detail/saturation ratios compare against the front resized to
    # the view's resolution: gradient energy is resolution-dependent,
    # and a 1024px front vs 256px views skews the ratio by ~1.7x.
    front_at_px = {}
    def _front_at(size):
        if size not in front_at_px:
            front_at_px[size] = view_signals(
                front_im.resize(size, Image.BILINEAR))
        return front_at_px[size]

    per_view = {}
    for az in azimuths:
        s = dict(sigs[az])
        s["azimuth"] = az
        s["elevation"] = elevations.get(az)
        if not s.get("empty") and not front_sig.get("empty"):
            fpx = _front_at(tuple(s["size"]))
            s["height_ratio_vs_front"] = round(
                s["height_frac"] / max(front_sig["height_frac"], 1e-9), 4)
            s["width_ratio_vs_front"] = round(
                s["width_frac"] / max(front_sig["width_frac"], 1e-9), 4)
            s["coverage_ratio_vs_front"] = round(
                s["coverage"] / max(front_sig["coverage"], 1e-9), 4)
            s["colour_distance_vs_front"] = round(float(np.linalg.norm(
                np.array(s["mean_colour"]) -
                np.array(front_sig["mean_colour"]))) / 441.7, 4)
            s["detail_ratio_vs_front"] = round(
                s["detail_gradient"] /
                max(fpx["detail_gradient"], 1e-9), 4)
            s["saturation_ratio_vs_front"] = round(
                s["mean_saturation"] /
                max(fpx["mean_saturation"], 1e-9), 4)
        per_view[f"az{az:03d}"] = s

    verdict = consistency_verdict(front_sig, sigs)
    cardinal = _cardinal_map(azimuths)

    # Inter-view diversity at a common 128px: collapse detector.
    small = {az: _resized_float(images[az], (128, 128)) for az in azimuths}
    pair_psnrs, near_dup = [], []
    for a, b in itertools.combinations(azimuths, 2):
        p = psnr(small[a], small[b])
        pair_psnrs.append(p)
        if p > FLAG_COLLAPSE_PSNR:
            near_dup.append({"pair": [a, b], "psnr": _finite(p)})
    finite_pairs = [p for p in pair_psnrs if math.isfinite(p)]

    live = [per_view[f"az{az:03d}"] for az in azimuths
            if not per_view[f"az{az:03d}"].get("empty")]
    def _agg(key):
        vals = [v[key] for v in live if key in v]
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 4),
                "median": round(float(np.median(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4)}

    flags = []
    cd = _agg("colour_distance_vs_front")
    if cd and cd["mean"] > FLAG_COLOUR_DIST:
        flags.append(f"colour drift: mean colour distance {cd['mean']:.2f} "
                     f"> {FLAG_COLOUR_DIST} (controller allows "
                     f"{COLOUR_DIST_MAX})")
    dr = _agg("detail_ratio_vs_front")
    if dr and dr["median"] < FLAG_DETAIL_RATIO:
        flags.append(f"low detail: median detail ratio {dr['median']:.2f} "
                     f"< {FLAG_DETAIL_RATIO} vs front")
    if near_dup:
        flags.append(f"view collapse: {len(near_dup)} near-duplicate "
                     f"pair(s) with pairwise PSNR > {FLAG_COLLAPSE_PSNR} dB")
    hr = _agg("height_ratio_vs_front")
    if hr and not (FLAG_HEIGHT_RATIO[0] <= hr["median"] <= FLAG_HEIGHT_RATIO[1]):
        flags.append(f"height shift: median height ratio {hr['median']:.2f} "
                     f"outside {FLAG_HEIGHT_RATIO}")
    if not cardinal["back"] or not cardinal["back"]["exact"]:
        off = cardinal["back"]["off_by_degrees"] if cardinal["back"] else None
        flags.append(f"no exact back: nearest azimuth "
                     f"{cardinal['back']['azimuth'] if cardinal['back'] else None} "
                     f"(off {off}deg)")

    # Ground truth: exact azimuth matches only.
    gt_report = None
    if gt_dir:
        gt_views, _ = discover_views(gt_dir)
        rows, unmatched = {}, []
        for az in azimuths:
            if az not in gt_views:
                unmatched.append(az)
                continue
            gt_im = _load_rgb(gt_views[az])
            size = gt_im.size
            pred = _resized_float(images[az], size)
            gt = _resized_float(gt_im, size)
            gt_mask, _ = _subject_mask(
                np.asarray(gt_im).astype(np.int16))
            mask3 = np.repeat(gt_mask[:, :, None], 3, axis=2)
            copy_front = _resized_float(front_im, size)
            rows[f"az{az:03d}"] = {
                "psnr": _finite(psnr(pred, gt)),
                "psnr_subject_masked": _finite(psnr(pred, gt, mask3)),
                "ssim_uniform11": round(ssim(pred, gt), 4),
                "copy_front_psnr": _finite(psnr(copy_front, gt)),
                "copy_front_ssim_uniform11": round(ssim(copy_front, gt), 4),
            }
            r = rows[f"az{az:03d}"]
            if r["psnr"] is not None and r["copy_front_psnr"] is not None:
                r["psnr_delta_vs_copy_front"] = round(
                    r["psnr"] - r["copy_front_psnr"], 4)
        def _mean(key):
            vals = [r[key] for r in rows.values() if r.get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None
        gt_report = {
            "gt_dir": os.path.abspath(gt_dir),
            "matched_azimuths": sorted(int(k[2:]) for k in rows),
            "unmatched_azimuths": unmatched,
            "per_view": rows,
            "mean_psnr": _mean("psnr"),
            "mean_psnr_subject_masked": _mean("psnr_subject_masked"),
            "mean_ssim_uniform11": _mean("ssim_uniform11"),
            "mean_copy_front_psnr": _mean("copy_front_psnr"),
            "mean_copy_front_ssim_uniform11":
                _mean("copy_front_ssim_uniform11"),
            "mean_psnr_delta_vs_copy_front":
                _mean("psnr_delta_vs_copy_front"),
            "note": "exact-azimuth matches only; unmatched azimuths "
                    "are never compared to a neighbouring azimuth",
        }

    return {
        "label": label or meta.get("synthesis_model") or
                 os.path.basename(view_dir.rstrip("/")),
        "view_dir": view_dir,
        "source": source,
        "front": {"path": os.path.abspath(front_path),
                  "sha256": front_hash,
                  "signals": front_sig},
        "synthesis_model": meta.get("synthesis_model"),
        "n_views": len(azimuths),
        "azimuths": azimuths,
        "elevations": {f"az{az:03d}": elevations.get(az)
                       for az in azimuths},
        "view_px": sorted({tuple(sigs[az]["size"]) for az in azimuths}),
        "cardinal": cardinal,
        "exact_back": bool(cardinal["back"] and cardinal["back"]["exact"]),
        "exact_right": bool(cardinal["right"] and cardinal["right"]["exact"]),
        "exact_left": bool(cardinal["left"] and cardinal["left"]["exact"]),
        "normals": {"azimuths": sorted(normals),
                    "exact_back_normal": 180 in normals},
        "consistency": verdict,
        "per_view": per_view,
        "aggregate_vs_front": {
            "colour_distance": cd,
            "height_ratio": hr,
            "width_ratio": _agg("width_ratio_vs_front"),
            "coverage_ratio": _agg("coverage_ratio_vs_front"),
            "detail_ratio": dr,
            "saturation_ratio": _agg("saturation_ratio_vs_front"),
            "coverage": _agg("coverage"),
        },
        "diversity": {
            "mean_pairwise_psnr_128px":
                round(float(np.mean(finite_pairs)), 4) if finite_pairs else None,
            "min_pairwise_psnr_128px":
                round(float(np.min(finite_pairs)), 4) if finite_pairs else None,
            "near_duplicate_pairs": near_dup,
        },
        "flags": flags,
        "ground_truth": gt_report,
        "latency": {"synthesis_seconds": latency_seconds,
                    "synthesis_source": latency_source,
                    "benchmark_scoring_seconds":
                        round(time.perf_counter() - t0, 4)},
        "honest_note": "synthesized sides are generated evidence, not "
                       "true hidden-side sight; consistency/flags catch "
                       "a wrong or collapsed object, not wrong invented "
                       "detail. Quality vs another model needs the "
                       "same-reference protocol (BENCHMARK-2026-12-07.md).",
    }


# ---------------------------------------------------------------- CLI
def _fmt(x, spec=".2f"):
    return "  n/a" if x is None else format(x, spec)


def print_human(reports):
    hashes = {r["front"]["sha256"] for r in reports}
    if len(reports) > 1 and len(hashes) > 1:
        print("WARNING: front references differ between sets "
              "(sha256 mismatch) -- NOT a same-reference comparison.\n")
    for r in reports:
        agg = r["aggregate_vs_front"]
        print(f"== {r['label']}  ({r['view_dir']})")
        print(f"   views {r['n_views']} azimuths {r['azimuths']} "
              f"px {r['view_px']} source {r['source']}")
        print(f"   front sha256 {r['front']['sha256'][:16]}... "
              f"coverage {_fmt(r['front']['signals'].get('coverage'))} "
              f"mean_colour {r['front']['signals'].get('mean_colour')}")
        print(f"   exact back {r['exact_back']} "
              f"(nearest az{r['cardinal']['back']['azimuth']:03d}, off "
              f"{r['cardinal']['back']['off_by_degrees']}deg)  "
              f"exact right {r['exact_right']}  exact left {r['exact_left']}  "
              f"normals {r['normals']['azimuths'] or 'none'}")
        print(f"   consistency: {r['consistency']['action'].upper()}")
        for c in r["consistency"]["checks"]:
            print(f"     [{c['verdict']}] {c['detail']}")
        print(f"   vs front (mean/median): colour_dist "
              f"{_fmt(agg['colour_distance']['mean'])}/"
              f"{_fmt(agg['colour_distance']['median'])}  height_ratio "
              f"{_fmt(agg['height_ratio']['mean'])}/"
              f"{_fmt(agg['height_ratio']['median'])}  coverage_ratio "
              f"{_fmt(agg['coverage_ratio']['mean'])}/"
              f"{_fmt(agg['coverage_ratio']['median'])}  detail_ratio "
              f"{_fmt(agg['detail_ratio']['mean'])}/"
              f"{_fmt(agg['detail_ratio']['median'])}  saturation_ratio "
              f"{_fmt(agg['saturation_ratio']['mean'])}/"
              f"{_fmt(agg['saturation_ratio']['median'])}")
        print(f"   diversity: mean pairwise PSNR@128 "
              f"{_fmt(r['diversity']['mean_pairwise_psnr_128px'])} dB, "
              f"near-duplicate pairs "
              f"{len(r['diversity']['near_duplicate_pairs'])}")
        lat = r["latency"]
        print(f"   latency: synthesis "
              f"{_fmt(lat['synthesis_seconds'], '.1f')}s "
              f"({lat['synthesis_source'] or 'not recorded'}), "
              f"scoring {lat['benchmark_scoring_seconds']}s")
        gt = r["ground_truth"]
        if gt:
            print(f"   GT matched {gt['matched_azimuths']} "
                  f"unmatched {gt['unmatched_azimuths']}: mean PSNR "
                  f"{_fmt(gt['mean_psnr'])} (copy-front "
                  f"{_fmt(gt['mean_copy_front_psnr'])}, delta "
                  f"{_fmt(gt['mean_psnr_delta_vs_copy_front'], '+.2f')}) "
                  f"SSIM {_fmt(gt['mean_ssim_uniform11'], '.4f')} "
                  f"(copy-front {_fmt(gt['mean_copy_front_ssim_uniform11'], '.4f')})")
        for f in r["flags"]:
            print(f"   FLAG: {f}")
        print()


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Score multi-view set(s) vs front (SlushView benchmark)")
    p.add_argument("dirs", nargs="+", help="view-set dir(s) with "
                   "view_azNNN.png (or tile.png) + front.png")
    p.add_argument("--front", help="front reference for all dirs")
    p.add_argument("--gt", help="ground-truth view dir")
    p.add_argument("--label", help="label (single dir only)")
    p.add_argument("--latency-seconds", type=float,
                   help="synthesis latency (single dir only)")
    p.add_argument("--latency", action="append", default=[],
                   metavar="LABEL=SECONDS",
                   help="synthesis latency per label/dir name (repeat)")
    p.add_argument("--json", action="store_true", help="emit JSON")
    p.add_argument("--out", help="also write full JSON report here")
    args = p.parse_args(argv)

    lat_by_key = {}
    for item in args.latency:
        if "=" not in item:
            p.error(f"--latency needs LABEL=SECONDS, got {item!r}")
        k, v = item.rsplit("=", 1)
        lat_by_key[k] = float(v)

    reports = []
    for d in args.dirs:
        key_candidates = [os.path.basename(os.path.abspath(d).rstrip("/")), d]
        lat = args.latency_seconds if len(args.dirs) == 1 else None
        for k in key_candidates:
            if k in lat_by_key:
                lat = lat_by_key[k]
        try:
            reports.append(score_view_set(
                d, front_path=args.front, gt_dir=args.gt,
                latency_seconds=lat,
                label=args.label if len(args.dirs) == 1 else None))
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    # --latency may key on the resolved label (model name) too.
    for r in reports:
        if r["latency"]["synthesis_seconds"] is None and \
                r["label"] in lat_by_key:
            r["latency"]["synthesis_seconds"] = lat_by_key[r["label"]]
            r["latency"]["synthesis_source"] = "supplied"

    payload = reports[0] if len(reports) == 1 else {
        "sets": reports,
        "same_front_reference":
            len({r["front"]["sha256"] for r in reports}) == 1}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print_human(reports)
    return 3 if any(r["consistency"]["action"] == "hold"
                    for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
