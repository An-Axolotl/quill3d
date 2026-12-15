"""Synthetic quilling scenes for training the ViT segmenter.

A scene is a list of exact parametric elements (5-petal blossoms, teardrop leaves, eyes, round coils,
stems/branches, background regions).  Two images come out of one scene:
  * the INPUT: a photo/illustration/quilled-paper rendering of *perturbed* shapes (blobby, blurred,
    noisy, overlapping) -- what a real photo of the subject looks like;
  * the LABELS: the exact shapes -- class, outline (incl. petal dividers), strip direction, instance
    centre/offset, flower radius + rotation, stacking depth.
So the network learns to map imprecise photo shapes onto exact quilling shapes.

classes: 0 region (flow-filled background), 1 petal, 2 flower centre, 3 teardrop/leaf, 4 eye, 5 coil, 6 stem/branch
"""
import math
import numpy as np
import cv2

from flowers import radius as flower_radius

NCLS = 7
CLASS_NAMES = ["region", "petal", "centre", "teardrop", "eye", "coil", "stem"]
THING = {1, 2, 3, 4, 5}   # classes with an instance centre (petal + centre share the flower's)


def smooth_noise(rng, H, W, scale, octaves=2):
    out = np.zeros((H, W), np.float32)
    amp = 1.0
    for o in range(octaves):
        s = max(2, int(scale / (2 ** o)))
        g = rng.standard_normal((H // s + 2, W // s + 2)).astype(np.float32)
        out += amp * cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5
    return out / (np.abs(out).max() + 1e-6)


# ---------- palettes ----------
PINKS = [(248, 200, 215), (240, 160, 190), (230, 120, 160), (255, 230, 238), (250, 250, 250), (220, 80, 120),
         (200, 40, 70), (255, 200, 120), (250, 240, 150), (200, 170, 240), (160, 200, 255), (255, 150, 90)]
GREENS = [(90, 150, 70), (60, 120, 60), (140, 180, 90), (40, 90, 60), (170, 200, 120)]
DARKS = [(40, 30, 25), (70, 50, 40), (20, 20, 20), (100, 75, 60), (60, 60, 70)]
SKIES = [(200, 220, 240), (235, 240, 245), (180, 200, 230), (250, 245, 235), (210, 230, 245), (120, 160, 210),
         (245, 225, 200), (230, 230, 230), (90, 120, 170), (40, 60, 110), (250, 250, 250), (160, 190, 150)]


def jitter(rng, c, s=18):
    return np.clip(np.array(c, np.float32) + rng.normal(0, s, 3), 0, 255)


class Scene:
    def __init__(self, S, rng):
        self.S, self.rng = S, rng
        self.els = []   # dicts: cls, canon mask fn, perturbed mask, colour, depth, flower params

    # -------- element generators (masks in full-image coords, bool) --------
    def _grid(self, cx, cy, r):
        S = self.S
        x0, x1 = max(0, int(cx - r - 2)), min(S, int(cx + r + 3))
        y0, y1 = max(0, int(cy - r - 2)), min(S, int(cy + r + 3))
        if x1 <= x0 or y1 <= y0:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        return (y0, y1, x0, x1), xx, yy

    def flower(self, cx, cy, R, rot, col, ccol, depth):
        g = self._grid(cx, cy, R * 1.35)
        if g is None:
            return
        (y0, y1, x0, x1), xx, yy = g
        th = np.arctan2(yy - cy, xx - cx); rr = np.hypot(xx - cx, yy - cy)
        canon = rr <= flower_radius(th, R, rot)
        # perturbed photo shape: per-petal scale, wobble, rotation error, centre offset
        rng = self.rng
        k = rng.uniform(0, 1)
        ps = 1 + rng.normal(0, 0.12 * k, 5)
        idx = (np.floor(((th - rot) / (2 * math.pi / 5) + 0.5)) % 5).astype(int)
        wob = 1 + 0.06 * k * np.sin(3 * th + rng.uniform(0, 6)) + 0.05 * k * np.sin(7 * th + rng.uniform(0, 6))
        dr = rng.normal(0, 0.12 * k)
        pert = rr <= flower_radius(th, R, rot + dr) * ps[idx] * wob * rng.uniform(0.92, 1.1)
        rc = 0.2 * R
        centre = rr <= rc
        # petal index map (for per-petal strip direction + dividers)
        loc = np.angle(np.exp(1j * (th - rot) * 5)) / 5          # angle from nearest tip
        valley = np.abs(np.abs(loc) - math.pi / 5) * rr          # px distance to a valley ray
        self.els.append(dict(cls=1, box=(y0, y1, x0, x1), canon=canon & ~centre, pert=pert, col=col, depth=depth,
                             centre=(cx, cy), fl=(R, rot), petal=idx, valley=valley & 0 if False else valley,
                             ccanon=centre, ccol=ccol, crad=rc * rng.uniform(0.7, 1.4), rr=rr, th=th))

    def stroke_shape(self, cls, cx, cy, L, Wd, ang, col, depth):
        """teardrop (round at one end, pointed at the other) or eye (pointed both ends)."""
        g = self._grid(cx, cy, L * 0.6 + Wd)
        if g is None:
            return
        (y0, y1, x0, x1), xx, yy = g
        ca, sa = math.cos(ang), math.sin(ang)
        u = ((xx - cx) * ca + (yy - cy) * sa) / L + 0.5    # 0..1 along the axis
        v = (-(xx - cx) * sa + (yy - cy) * ca)
        uc = np.clip(u, 0, 1)
        if cls == 3:
            w = Wd * np.sqrt(np.clip(np.sin(math.pi * uc ** 0.65), 0, 1)) * (1 - uc) ** 0.25
        else:
            w = Wd * np.sin(math.pi * uc) ** 0.9
        canon = (u >= 0) & (u <= 1) & (np.abs(v) <= w)
        k = self.rng.uniform(0, 1)
        bend = 0.15 * k * Wd * np.sin(math.pi * uc) * self.rng.normal()
        pert = (u >= -0.03) & (u <= 1.03) & (np.abs(v - bend) <= w * self.rng.uniform(0.85, 1.2))
        self.els.append(dict(cls=cls, box=(y0, y1, x0, x1), canon=canon, pert=pert, col=col, depth=depth,
                             centre=(cx, cy)))

    def coil(self, cx, cy, r, col, depth):
        g = self._grid(cx, cy, r * 1.2)
        if g is None:
            return
        (y0, y1, x0, x1), xx, yy = g
        rr = np.hypot(xx - cx, yy - cy)
        th = np.arctan2(yy - cy, xx - cx)
        canon = rr <= r
        e = self.rng.uniform(0, 0.15)
        pert = rr <= r * (1 + e * np.cos(2 * th + self.rng.uniform(0, 6)))
        self.els.append(dict(cls=5, box=(y0, y1, x0, x1), canon=canon, pert=pert, col=col, depth=depth, centre=(cx, cy)))

    def branch(self, pts, w0, col, depth):
        S = self.S
        canon = np.zeros((S, S), np.uint8)
        n = len(pts)
        for i in range(n - 1):
            w = max(1, int(round(w0 * (1 - 0.7 * i / n))))
            cv2.line(canon, tuple(np.int32(pts[i])), tuple(np.int32(pts[i + 1])), 1, w, cv2.LINE_AA)
        pert = canon.copy()
        k = self.rng.integers(0, 3)
        if k:
            pert = cv2.dilate(pert, np.ones((k + 1, k + 1), np.uint8)) if self.rng.random() < 0.5 else pert
        self.els.append(dict(cls=6, box=(0, S, 0, S), canon=canon > 0, pert=pert > 0, col=col, depth=depth, centre=None))


def random_walk(rng, S, start, n, step, ang):
    pts = [np.array(start, np.float32)]
    for _ in range(n):
        ang += rng.normal(0, 0.35)
        pts.append(pts[-1] + step * np.array([math.cos(ang), math.sin(ang)], np.float32))
    return pts


def make_scene(S, rng):
    sc = Scene(S, rng)
    # ---- background regions: horizontal bands and blobs (each its own region instance) ----
    reg = np.zeros((S, S), np.int32)
    nb = rng.integers(1, 5)
    xs = np.arange(S, dtype=np.float32)
    ys = np.sort(rng.uniform(0.15, 0.9, nb - 1)) * S
    yy = np.arange(S, dtype=np.float32)[:, None]
    for i, y in enumerate(ys):
        b = y + sum(rng.uniform(2, 25) * np.sin(xs * rng.uniform(0.005, 0.04) + rng.uniform(0, 6)) for _ in range(2))
        reg[yy >= b[None]] = i + 1
    nblob = rng.integers(0, 4)
    for j in range(nblob):
        m = smooth_noise(rng, S, S, rng.uniform(40, 120)) > rng.uniform(0.3, 0.6)
        reg[m] = nb + j
    reg_cols = [jitter(rng, SKIES[rng.integers(len(SKIES))], 25) if rng.random() < 0.7 else
                jitter(rng, GREENS[rng.integers(len(GREENS))], 25) for _ in range(nb + nblob)]

    depth = 1
    # ---- branches ----
    branches = []
    for _ in range(rng.integers(0, 4)):
        start = (rng.uniform(-20, S + 20), rng.uniform(-20, S + 20))
        ang = math.atan2(S / 2 - start[1], S / 2 - start[0]) + rng.normal(0, 0.6)
        pts = random_walk(rng, S, start, rng.integers(6, 20), rng.uniform(10, 30), ang)
        col = jitter(rng, DARKS[rng.integers(len(DARKS))], 10)
        sc.branch(pts, rng.uniform(2, 14), col, depth)
        branches.append(pts)
        for _ in range(rng.integers(0, 4)):   # twigs
            p0 = pts[rng.integers(1, len(pts))]
            tw = random_walk(rng, S, p0, rng.integers(3, 8), rng.uniform(6, 15), rng.uniform(0, 6.3))
            sc.branch(tw, rng.uniform(1.5, 5), col, depth)
            branches.append(tw)
    depth += 1

    # ---- blossom clusters (overlapping, stacked), along branches or anywhere ----
    fcol_base = PINKS[rng.integers(len(PINKS))]
    ncl = rng.integers(1, 7)
    Rbase = rng.uniform(5, 28)
    for _ in range(ncl):
        if branches and rng.random() < 0.7:
            b = branches[rng.integers(len(branches))]
            c0 = b[rng.integers(len(b))]
        else:
            c0 = rng.uniform(0, S, 2)
        nf = rng.integers(1, 18)
        spread = Rbase * rng.uniform(0.6, 3)
        for _ in range(nf):
            R = Rbase * rng.uniform(0.6, 1.4)
            cx, cy = c0 + rng.normal(0, spread, 2)
            col = jitter(rng, fcol_base if rng.random() < 0.85 else PINKS[rng.integers(len(PINKS))], 14)
            ccol = jitter(rng, [(250, 210, 80), (200, 60, 80), (120, 40, 50), (255, 240, 200)][rng.integers(4)], 15)
            sc.flower(cx, cy, R, rng.uniform(0, 2 * math.pi / 5), col, ccol, depth)
            depth += 1
            if rng.random() < 0.25:  # a leaf next to it
                ang = rng.uniform(0, 2 * math.pi)
                L = R * rng.uniform(1.2, 2.5)
                sc.stroke_shape(3 if rng.random() < 0.6 else 4, cx + math.cos(ang) * (R + L / 2) * 0.8,
                                cy + math.sin(ang) * (R + L / 2) * 0.8, L, L * rng.uniform(0.18, 0.35), ang,
                                jitter(rng, GREENS[rng.integers(len(GREENS))]), depth - 2)
    # ---- loose leaves / eyes / coils ----
    for _ in range(rng.integers(0, 12)):
        cls = [3, 4, 5][rng.integers(3)]
        cx, cy = rng.uniform(0, S, 2)
        if cls == 5:
            sc.coil(cx, cy, rng.uniform(3, 18), jitter(rng, PINKS[rng.integers(len(PINKS))] if rng.random() < .5
                                                        else GREENS[rng.integers(len(GREENS))]), depth)
        else:
            L = rng.uniform(12, 70)
            sc.stroke_shape(cls, cx, cy, L, L * rng.uniform(0.15, 0.4), rng.uniform(0, 2 * math.pi),
                            jitter(rng, GREENS[rng.integers(len(GREENS))] if rng.random() < .7 else PINKS[rng.integers(len(PINKS))]), depth)
        depth += 1
    return sc, reg, reg_cols, depth


def tangent_field(mask, ang, wgt, box=None):
    """strip direction = tangent of the distance-transform level sets of `mask` (concentric strips)."""
    m = mask.astype(np.uint8)
    if m.sum() < 3:
        return
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    d = cv2.GaussianBlur(d, (0, 0), 1.0)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = mask & (mag > 0.05)
    t = np.arctan2(gy, gx) + math.pi / 2
    ang[sel] = t[sel]
    wgt[sel] = np.clip(mag[sel] * 2, 0, 1)


def render(S=392, seed=None, style=None):
    """returns img (S,S,3 uint8 BGR) and a dict of labels."""
    rng = np.random.default_rng(seed)
    sc, reg, reg_cols, ndepth = make_scene(S, rng)
    style = style or rng.choice(["photo", "photo", "illus", "quill"])

    # ---------- labels (exact shapes, painter's order) ----------
    cls = np.zeros((S, S), np.uint8)
    inst = np.zeros((S, S), np.int32)           # 0 = none; thing instances 1..
    part = reg.astype(np.int32) + 1             # every visible part (region / petal / element) for outlines
    depthm = np.zeros((S, S), np.float32)
    flR = np.zeros((S, S), np.float32); flrot = np.zeros((S, S), np.float32)
    npart = part.max() + 1
    centres = {}
    els = sorted(sc.els, key=lambda e: e["depth"])
    for i, e in enumerate(els):
        y0, y1, x0, x1 = e["box"]
        cm = e["canon"]
        sl = (slice(y0, y1), slice(x0, x1))
        if e["cls"] == 1:
            for p in range(5):
                pm = cm & (e["petal"] == p)
                part[sl][pm] = npart; npart += 1
            cls[sl][cm] = 1
            cls[sl][e["ccanon"]] = 2
            part[sl][e["ccanon"]] = npart; npart += 1
            full = cm | e["ccanon"]
            inst[sl][full] = i + 1
            depthm[sl][full] = e["depth"]
            flR[sl][full] = e["fl"][0]; flrot[sl][full] = e["fl"][1]
        else:
            cls[sl][cm] = e["cls"]
            part[sl][cm] = npart; npart += 1
            if e["cls"] in THING:
                inst[sl][cm] = i + 1
            depthm[sl][cm] = e["depth"]
        if e["centre"] is not None:
            centres[i + 1] = (e["centre"], e)
    # outlines: boundary between different parts (incl. petal dividers + region dividers)
    pf = part.astype(np.float32)
    edge = (cv2.dilate(pf, np.ones((3, 3))) != cv2.erode(pf, np.ones((3, 3)))).astype(np.uint8)
    # strip direction per part
    ang = np.zeros((S, S), np.float32); wgt = np.zeros((S, S), np.float32)
    for p in np.unique(part):
        m = part == p
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = max(0, ys.min() - 2), min(S, ys.max() + 3), max(0, xs.min() - 2), min(S, xs.max() + 3)
        a_, w_ = ang[y0:y1, x0:x1], wgt[y0:y1, x0:x1]
        tangent_field(m[y0:y1, x0:x1], a_, w_)
    # instance centre heatmap + offsets
    heat = np.zeros((S, S), np.float32)
    off = np.zeros((2, S, S), np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    present = np.unique(inst)
    for iid in present[present > 0]:
        (cx, cy), e = centres[iid]
        m = inst == iid
        if m.sum() < 6:
            inst[m] = 0
            continue
        sz = math.sqrt(m.sum())
        sig = max(1.5, 0.12 * sz)
        y0, y1 = int(max(0, cy - 3 * sig)), int(min(S, cy + 3 * sig + 1))
        x0, x1 = int(max(0, cx - 3 * sig)), int(min(S, cx + 3 * sig + 1))
        if y1 > y0 and x1 > x0:
            g = np.exp(-((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / (2 * sig ** 2))
            heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], g)
        off[0][m] = cx - xx[m]; off[1][m] = cy - yy[m]
    depthm = depthm / max(1, ndepth)

    # ---------- input rendering (perturbed shapes) ----------
    img = np.zeros((S, S, 3), np.float32)
    for r in range(reg.max() + 1):
        m = reg == r
        c = reg_cols[r]
        grad = smooth_noise(rng, S, S, rng.uniform(60, 200))[..., None] * rng.uniform(5, 30)
        img[m] = (c + grad)[m]
    if style == "photo":   # soft photographic texture on regions
        img += smooth_noise(rng, S, S, 8, 3)[..., None] * rng.uniform(0, 12)
    for e in els:
        y0, y1, x0, x1 = e["box"]
        sl = (slice(y0, y1), slice(x0, x1))
        pm = e["pert"]
        if style == "photo" and e["cls"] != 6 and rng.random() < 0.5:   # blobby: soften petal valleys
            s = max(1.0, 0.12 * (e["fl"][0] if e["cls"] == 1 else 8))
            pm = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), s) > rng.uniform(0.3, 0.5)
        col = np.array(e["col"], np.float32)
        patch = img[sl]
        if e["cls"] == 1:
            rr = e["rr"]; R = e["fl"][0]
            shade = col[None, None] * (1 - 0.15 * np.clip(1 - rr / R, 0, 1)[..., None]) + \
                rng.uniform(-10, 25) * np.clip(rr / R, 0, 1)[..., None]
            if style != "quill" and rng.random() < 0.5:   # petal veins
                v = (np.cos(e["th"] * rng.integers(12, 30)) > 0.85) & (rr > 0.25 * R)
                shade = shade - v[..., None] * rng.uniform(5, 20)
            patch[pm] = shade[pm]
            cm_ = rr <= e["crad"]
            patch[cm_] = e["ccol"]
            if rng.random() < 0.6:   # stamens: dots around the centre
                for k in range(rng.integers(3, 9)):
                    a_ = rng.uniform(0, 6.3); d_ = e["crad"] * rng.uniform(1.0, 2.0)
                    cx_, cy_ = e["centre"][0] - x0 + d_ * math.cos(a_), e["centre"][1] - y0 + d_ * math.sin(a_)
                    cv2.circle(patch, (int(cx_), int(cy_)), max(1, int(R * 0.05)), tuple(map(float, e["ccol"])), -1)
        else:
            patch[pm] = col
        if style == "illus":
            cnts, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(patch, cnts, -1, tuple(map(float, col * rng.uniform(0.3, 0.7))), 1)
    if style == "quill":   # paper strips: concentric lines along the strip direction, with shading
        pitch = rng.uniform(2.0, 4.0)
        dist = np.zeros((S, S), np.float32)
        for p in np.unique(part):
            m = (part == p).astype(np.uint8)
            dist = np.where(m > 0, cv2.distanceTransform(m, cv2.DIST_L2, 3), dist)
        line = np.abs(((dist / pitch) % 1) - 0.5) < 0.18
        img = img * (1 - 0.25 * line[..., None]) + 0.08 * 255 * (~line)[..., None] * rng.uniform(0, 1)
        img = img * (1 - 0.35 * edge[..., None])
        # light from top-left: walls cast a little shade
        sh = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 1.5)
        img = img - np.roll(np.roll(sh, 2, 0), 2, 1)[..., None] * 30
    # camera: blur, noise, colour cast, downscale, jpeg
    if rng.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.8 if style == "photo" else 0.8))
    img = img * rng.uniform(0.85, 1.15, 3) + rng.normal(0, 8, 3)
    img += rng.normal(0, rng.uniform(0, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        f = rng.uniform(0.4, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 95))])
        img = cv2.imdecode(enc, 1)
    img = img[..., ::-1].copy()  # RGB palettes -> BGR

    # flower params: log R and 5-fold rotation as (cos 5r, sin 5r)
    fmask = (cls == 1) | (cls == 2)
    lab = dict(cls=cls, edge=edge, ang=ang, angw=wgt, heat=heat, off=off, inst=inst, depth=depthm.astype(np.float32),
               fmask=fmask, flogR=np.log(np.maximum(flR, 1)).astype(np.float32),
               frot=np.stack([np.cos(5 * flrot), np.sin(5 * flrot)]).astype(np.float32), style=style)
    return img, lab


if __name__ == "__main__":
    import sys, time
    out = sys.argv[1] if len(sys.argv) > 1 else "synth_samples.png"
    t = time.time()
    rows = []
    for s in range(6):
        img, L = render(392, seed=s)
        pal = np.array([(200, 200, 200), (180, 120, 255), (0, 200, 255), (60, 160, 60), (160, 220, 60), (255, 120, 0), (40, 40, 40)], np.uint8)
        c = pal[L["cls"]].copy(); c[L["edge"] > 0] = 0
        a = L["ang"]; hsv = np.stack([((a % math.pi) / math.pi * 179), np.full_like(a, 200), L["angw"] * 255], -1).astype(np.uint8)
        o = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        h = cv2.applyColorMap((L["heat"] * 255).astype(np.uint8), cv2.COLORMAP_JET)
        rows.append(np.hstack([img, c, o, h]))
    print("per sample %.3f s" % ((time.time() - t) / 6))
    cv2.imwrite(out, np.vstack(rows))
