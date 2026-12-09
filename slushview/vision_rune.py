"""Vision Rune VR001 binding for SlushView.

Canonical rune (NCO_VISION_RUNE_VR001 v1.0, immutable #11):
outer ring, north notch, center dot, 7 cogs 1011001,
chords 0->3 and 2->6, eye sector 5-6.
Canonical token: VR1|ORI=N|CENTER=1|COGS=1011001|CHORDS=03,26|EYE=56|CHK=PASS
Decode states: RECONSTRUCT / HOLD / FAIL_CLOSED. Invalid or
ambiguous input never reconstructs (hold, fail closed).

SlushView binding (8 azimuths, one tiled pass):
- CENTER=1 binds az000 (front, the reference the views hang from).
- COGS 0..6 bind az045,090,135,180,225,270,315 in order.
  Cog bit 1 = anchored view (extra training weight + gate check),
  bit 0 = free view.
- CHORDS 03,26 bind view pairs (az045,az180) and (az135,az315):
  training matches the target chord delta (foreground mean colour +
  coverage difference), it does not force the pair equal.
- EYE=56 is the watched sector az270-az315: extra weight in
  training, and the gate checks those views first.
- bind_views() hash-binds a view set to the token (memory-card
  style root). verify() returns RECONSTRUCT only for the exact
  canonical token with all bound hashes matching; a near tamper
  (one cog flipped, eye removed, swapped views) returns HOLD;
  anything malformed / missing returns FAIL_CLOSED. No views are
  released on HOLD or FAIL_CLOSED.
"""
import hashlib, json, re

CANONICAL = "VR1|ORI=N|CENTER=1|COGS=1011001|CHORDS=03,26|EYE=56|CHK=PASS"
COGS = "1011001"
CHORDS = [(0, 3), (2, 6)]
EYE = (5, 6)
AZIMUTHS = list(range(0, 360, 45))
# cog index -> azimuth; center -> az000
COG_AZ = {i: 45 * (i + 1) for i in range(7)}
AZ_COG = {az: i for i, az in COG_AZ.items()}
CHORD_AZ = [(COG_AZ[a], COG_AZ[b]) for a, b in CHORDS]
EYE_AZ = tuple(COG_AZ[i] for i in EYE)

_TOKEN_RE = re.compile(
    r"^VR1\|ORI=(?P<ori>[NSEW])\|CENTER=(?P<center>[01])"
    r"\|COGS=(?P<cogs>[01]{7})\|CHORDS=(?P<chords>[0-6]{2},[0-6]{2})"
    r"\|EYE=(?P<eye>[0-6]{2})\|CHK=(?P<chk>PASS|FAIL)$")


def parse(token):
    m = _TOKEN_RE.match(token or "")
    return m.groupdict() if m else None


def similarity(token):
    """Field-level similarity to canonical, 0..1 (archive tamper
    cases scored ~0.91-0.92 and HOLD)."""
    p = parse(token)
    if p is None:
        return 0.0
    score, total = 0.0, 0.0
    for key, want, w in [("ori", "N", 1), ("center", "1", 1),
                         ("chords", "03,26", 2), ("eye", "56", 2),
                         ("chk", "PASS", 1)]:
        total += w
        score += w if p[key] == want else 0
    total += 7
    score += sum(a == b for a, b in zip(p["cogs"], COGS))
    return score / total


def decode(token):
    """RECONSTRUCT only on the exact canonical token."""
    if token == CANONICAL:
        return {"state": "RECONSTRUCT", "confidence": 1.0, "token": token}
    sim = similarity(token)
    if parse(token) is not None and sim >= 0.85:
        return {"state": "HOLD", "confidence": round(sim, 6),
                "token": token,
                "reason": "near-canonical tamper/ambiguity: hold, "
                          "no reconstruction"}
    return {"state": "FAIL_CLOSED", "confidence": round(sim, 6),
            "token": token, "reason": "not the canonical VR001 token"}


def view_weights():
    """Per-azimuth training weight from cogs + eye sector."""
    w = {0: 1.5}  # center
    for i, az in COG_AZ.items():
        w[az] = 1.0 + (0.5 if COGS[i] == "1" else 0.0)
    for az in EYE_AZ:
        w[az] += 0.5
    return w


def _hash_view(v):
    if isinstance(v, (bytes, bytearray)):
        return hashlib.sha256(bytes(v)).hexdigest()
    if isinstance(v, str):  # path
        return hashlib.sha256(open(v, "rb").read()).hexdigest()
    import numpy as np
    a = np.ascontiguousarray(v)
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def bind_views(views, token=CANONICAL):
    """Hash-bind {azimuth: array|bytes|path} to the token.
    Returns manifest, or a HOLD/FAIL_CLOSED verdict (no manifest)
    if the token is not canonical or a bound view is missing."""
    d = decode(token)
    if d["state"] != "RECONSTRUCT":
        return d
    missing = [az for az in AZIMUTHS if az not in views]
    if missing:
        return {"state": "FAIL_CLOSED", "confidence": 0.0,
                "reason": f"missing bound views {missing}"}
    hashes = {str(az): _hash_view(views[az]) for az in AZIMUTHS}
    root = hashlib.sha256(
        (token + json.dumps(hashes, sort_keys=True)).encode()).hexdigest()
    return {"state": "RECONSTRUCT", "confidence": 1.0, "token": token,
            "view_sha256": hashes, "root": root,
            "anchored_azimuths": [0] + [COG_AZ[i] for i in range(7)
                                        if COGS[i] == "1"],
            "chords_az": [list(c) for c in CHORD_AZ],
            "eye_azimuths": list(EYE_AZ)}


def verify(manifest, views, token=CANONICAL):
    """Re-check a bound view set. Eye sector checked first.
    Exact match RECONSTRUCT; swapped/altered views HOLD;
    missing views or bad token FAIL_CLOSED."""
    d = decode(token)
    if d["state"] != "RECONSTRUCT":
        return d
    if not manifest or manifest.get("token") != CANONICAL:
        return {"state": "FAIL_CLOSED", "confidence": 0.0,
                "reason": "manifest not bound to canonical token"}
    missing = [az for az in AZIMUTHS if az not in views]
    if missing:
        return {"state": "FAIL_CLOSED", "confidence": 0.0,
                "reason": f"missing bound views {missing}"}
    order = list(EYE_AZ) + [az for az in AZIMUTHS if az not in EYE_AZ]
    bad = [az for az in order
           if _hash_view(views[az]) != manifest["view_sha256"][str(az)]]
    if bad:
        return {"state": "HOLD", "confidence": round(
            1 - len(bad) / len(AZIMUTHS), 6),
            "reason": f"bound view mismatch at azimuths {bad}: hold, "
                      "no reconstruction"}
    return {"state": "RECONSTRUCT", "confidence": 1.0,
            "root": manifest["root"]}
