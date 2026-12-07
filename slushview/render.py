"""Our-own training data: procedural 3D objects rendered orthographic
from the 8 SlushView azimuths. Pure numpy, no external assets, so
every training pair is commercial-clean by construction.

Object = union of coloured ellipsoids/boxes in a voxel grid.
Renderer = orthographic raycast along the view direction with
lambert shading + exact normals from the voxel surface. This is the
seed corpus generator; stage 2 adds Blender renders of Gary's own
packs/avatar through the same (front -> 8 views + normals) contract.
"""
import numpy as np

GRID = 48

def make_object(rng):
    """Random asymmetric object: main body + appendages, distinct
    colours per part so view identity is learnable/checkable."""
    occ = np.zeros((GRID, GRID, GRID), bool)
    col = np.zeros((GRID, GRID, GRID, 3), np.float32)
    zz, yy, xx = np.mgrid[0:GRID, 0:GRID, 0:GRID]
    parts = []
    n = rng.integers(3, 6)
    for i in range(n):
        c = rng.uniform(0.32, 0.68, 3) * GRID
        if i == 0:
            c = np.array([GRID/2, GRID/2, GRID/2])
        r = rng.uniform(0.10, 0.26, 3) * GRID
        if i == 0:
            r = rng.uniform(0.18, 0.30, 3) * GRID
        colour = rng.uniform(0.25, 1.0, 3)
        parts.append((c, r, colour))
        m = (((xx-c[0])/r[0])**2 + ((yy-c[1])/r[1])**2 +
             ((zz-c[2])/r[2])**2) <= 1.0
        occ |= m
        col[m] = colour
    return occ, col, parts

def render(occ, col, azimuth_deg, px=64):
    """Orthographic view. Azimuth 0 = front (looking along +z),
    90 = right side. Returns colour (px,px,3) float 0..1 on white
    and normal map (px,px,3) in view space, white background."""
    az = np.deg2rad(azimuth_deg)
    # view axes: right vector and depth direction in object space
    right = np.array([np.cos(az), 0, -np.sin(az)])
    fwd = np.array([np.sin(az), 0, np.cos(az)])   # into the scene
    up = np.array([0, 1, 0])
    coords = np.argwhere(occ)                     # (N,3) x,y,z
    colours = col[occ]
    centre = np.array([GRID/2]*3)
    rel = coords - centre
    u = rel @ right; v = rel @ up; depth = rel @ fwd
    scale = px / (GRID * 1.15)
    iu = np.clip((u * scale + px/2).astype(int), 0, px-1)
    iv = np.clip((px/2 - v * scale).astype(int), 0, px-1)
    order = np.argsort(-depth)                    # far first, near wins
    img = np.ones((px, px, 3), np.float32)
    nrm = np.ones((px, px, 3), np.float32)
    # surface normal approx: gradient of occupancy at the voxel
    gx = np.gradient(occ.astype(np.float32), axis=0)
    gy = np.gradient(occ.astype(np.float32), axis=1)
    gz = np.gradient(occ.astype(np.float32), axis=2)
    g = np.stack([gx[occ], gy[occ], gz[occ]], 1)
    gn = np.linalg.norm(g, axis=1, keepdims=True) + 1e-6
    g = -g / gn                                   # outward
    light = np.array([0.4, 0.8, -0.45]); light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.clip(g @ light, 0, 1)
    img[iv[order], iu[order]] = colours[order] * shade[order, None]
    view_n = np.stack([g @ right, g @ up, -(g @ fwd)], 1)
    nrm[iv[order], iu[order]] = view_n[order] * 0.5 + 0.5
    return np.clip(img, 0, 1), np.clip(nrm, 0, 1)

def make_sample(rng, px=64):
    occ, col, parts = make_object(rng)
    from .config import VIEWS
    front, _ = render(occ, col, 0, px)
    views = {}
    for v in VIEWS:
        c, n = render(occ, col, v["azimuth"], px)
        views[v["azimuth"]] = {"colour": c, "normal": n}
    return {"front": front, "views": views, "parts": len(parts)}
