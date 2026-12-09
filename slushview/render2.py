"""SlushView dataset v2: diverse own procedural objects.

v1 (render.py) = ellipsoids only; a model trained on it learns blobs.
v2 adds boxes, cylinders, cones, capsules and character-ish assemblies
(body/head/limbs/horns/wings/tail — Gary's avatar/pack domain) so view
identity (front vs back, left vs right) is actually learnable.
Pure numpy voxel raycast, exact normals, white background, ours only.
"""
import numpy as np

GRID = 56

def _grid():
    return np.mgrid[0:GRID, 0:GRID, 0:GRID].astype(np.float32)  # z,y,x

def make_object2(rng):
    occ = np.zeros((GRID, GRID, GRID), bool)
    col = np.zeros((GRID, GRID, GRID, 3), np.float32)
    zz, yy, xx = _grid()
    kind = rng.choice(["assembly", "character", "vehicle", "totem"],
                      p=[0.35, 0.35, 0.15, 0.15])
    def paint(mask, colour):
        occ[mask] = True
        col[mask] = colour
    def ellipsoid(c, r, colour):
        m = (((xx-c[0])/r[0])**2 + ((yy-c[1])/r[1])**2 +
             ((zz-c[2])/r[2])**2) <= 1.0
        paint(m, colour)
    def box(c, r, colour):
        m = ((np.abs(xx-c[0]) <= r[0]) & (np.abs(yy-c[1]) <= r[1]) &
             (np.abs(zz-c[2]) <= r[2]))
        paint(m, colour)
    def cylinder(c, r, h, colour, axis="y"):
        if axis == "y":
            m = (((xx-c[0])/r)**2 + ((zz-c[2])/r)**2 <= 1.0) & (np.abs(yy-c[1]) <= h)
        elif axis == "x":
            m = (((yy-c[1])/r)**2 + ((zz-c[2])/r)**2 <= 1.0) & (np.abs(xx-c[0]) <= h)
        else:
            m = (((xx-c[0])/r)**2 + ((yy-c[1])/r)**2 <= 1.0) & (np.abs(zz-c[2]) <= h)
        paint(m, colour)
    def cone(c, r, h, colour):
        t = np.clip((yy - (c[1]-h)) / (2*h), 0, 1)
        m = (((xx-c[0])/(r*(1-t)+0.5))**2 + ((zz-c[2])/(r*(1-t)+0.5))**2 <= 1.0) & (np.abs(yy-c[1]) <= h)
        paint(m, colour)
    def colour():
        return rng.uniform(0.2, 1.0, 3).astype(np.float32)
    C = GRID/2
    if kind == "character":
        body_c = colour(); head_c = colour(); acc = colour()
        ellipsoid([C, C-4, C], [8, 12, 6], body_c)                 # torso
        ellipsoid([C, C+13, C], [6.5, 6.5, 6], head_c)             # head
        ellipsoid([C-3, C+14, C-6], [1.6, 1.6, 1.6], [0.05]*3)     # eyes (front -z)
        ellipsoid([C+3, C+14, C-6], [1.6, 1.6, 1.6], [0.05]*3)
        for s in (-1, 1):                                          # arms/legs
            cylinder([C+s*11, C-2, C], 2.6, 9, body_c)
            cylinder([C+s*4.5, C-19, C], 3.0, 7, acc)
            cone([C+s*6, C+21, C], 2.2, 5, acc)                    # horns
            ellipsoid([C+s*14, C+6, C+7], [9, 12, 2.2], acc)       # wings (back +z)
        cylinder([C, C-10, C+11], 2.0, 9, acc, axis="z")           # tail
        ellipsoid([C, C+2, C-6.5], [4, 5, 1.8], acc)               # chest mark
    elif kind == "vehicle":
        body_c, acc = colour(), colour()
        box([C, C-4, C], [16, 5, 8], body_c)
        box([C-2, C+3, C], [9, 4.5, 7], acc)
        for sx in (-11, 11):
            for sz in (-8, 8):
                cylinder([C+sx, C-11, C+sz], 4.5, 2.0, [0.08]*3, axis="z")
        box([C+16.5, C-3, C], [1.2, 2.5, 6], [1.0, 0.9, 0.4])      # headlights +x
        box([C-16.5, C-3, C], [1.2, 2.5, 6], [0.9, 0.15, 0.15])
    elif kind == "totem":
        y = C - 18
        for i in range(rng.integers(3, 6)):
            r = rng.uniform(6, 11)
            if rng.random() < 0.5:
                box([C+rng.uniform(-3, 3), y+r/2, C], [r, r/2, r*0.8], colour())
            else:
                cylinder([C, y+r/2, C], r*0.8, r/2, colour())
            y += r
        cone([C, y+5, C], 6, 6, colour())
    else:  # assembly
        for i in range(rng.integers(3, 8)):
            c = [C+rng.uniform(-11, 11), C+rng.uniform(-13, 13), C+rng.uniform(-9, 9)]
            r = rng.uniform(3.5, 10, 3)
            shape = rng.choice(["e", "b", "c", "cone"])
            if shape == "e": ellipsoid(c, r, colour())
            elif shape == "b": box(c, r*0.8, colour())
            elif shape == "c": cylinder(c, r[0]*0.7, r[1], colour(),
                                         axis=rng.choice(["x", "y", "z"]))
            else: cone(c, r[0]*0.8, r[1], colour())
    return occ, col, kind

def render2(occ, col, azimuth_deg, px=96, elevation_deg=0):
    az, el = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    right = np.array([np.cos(az), 0, -np.sin(az)])
    fwd_h = np.array([np.sin(az), 0, np.cos(az)])
    up = np.array([0, np.cos(el), 0]) - fwd_h*np.sin(el)
    fwd = fwd_h*np.cos(el) + np.array([0, np.sin(el), 0])
    coords = np.argwhere(occ).astype(np.float32)  # z,y,x
    xyz = coords[:, ::-1]                          # x,y,z
    colours = col[occ]
    rel = xyz - GRID/2
    u, v, depth = rel @ right, rel @ up, rel @ fwd
    scale = px / (GRID * 1.18)
    iu = np.clip((u*scale + px/2).astype(int), 0, px-1)
    iv = np.clip((px/2 - v*scale).astype(int), 0, px-1)
    order = np.argsort(-depth)
    gx = np.gradient(occ.astype(np.float32), axis=2)
    gy = np.gradient(occ.astype(np.float32), axis=1)
    gz = np.gradient(occ.astype(np.float32), axis=0)
    g = np.stack([gx[occ], gy[occ], gz[occ]], 1)
    g = -g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)
    light = np.array([0.4, 0.8, -0.45]); light /= np.linalg.norm(light)
    shade = 0.45 + 0.55*np.clip(g @ light, 0, 1)
    img = np.ones((px, px, 3), np.float32)
    nrm = np.ones((px, px, 3), np.float32)
    img[iv[order], iu[order]] = colours[order] * shade[order, None]
    view_n = np.stack([g @ right, g @ up, -(g @ fwd)], 1)
    nrm[iv[order], iu[order]] = view_n[order]*0.5 + 0.5
    return np.clip(img, 0, 1), np.clip(nrm, 0, 1)

AZIMUTHS = [0, 45, 90, 135, 180, 225, 270, 315]

def make_sample2(rng, px=96):
    occ, col, kind = make_object2(rng)
    views = {}
    for az in AZIMUTHS:
        c, n = render2(occ, col, az, px)
        views[az] = {"colour": c, "normal": n}
    return {"front": views[0]["colour"], "views": views, "kind": kind}
