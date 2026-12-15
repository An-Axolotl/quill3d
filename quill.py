#!/usr/bin/env python3
"""Image -> 3D-printable paper-quilling relief (<= 4 filaments) -> Bambu 3MF / gcode.

Pipeline
  1. (optional) stylize.py: diffusion img2img to a flat, few-colour illustration.
  2. Foreground + palette: border-colour background removal, k-means in Lab.
  3. Quilling layout per colour region (all in mm):
       thin regions  -> scroll strips along the skeleton, curled at free ends
       thick regions -> outline strip + packed coils (loose coil / teardrop / eye),
                        tight coils (solid posts) where only a dot fits
  4. Strips = vertical walls (one extrusion line wide) on a thin backing plate.
  5. One multi-part object, one part per filament -> Bambu 3MF -> Bambu Studio CLI -> gcode.

Usage
  python quill.py in.jpg out_dir --width 150 --colors 3 --base white
"""
import argparse, json, math, os, subprocess, sys, uuid, zipfile
import numpy as np
import cv2
from shapely.geometry import LineString, Polygon, Point, MultiPolygon
from shapely.ops import unary_union
from shapely import affinity
from skimage.morphology import skeletonize
from sklearn.cluster import KMeans

NAMED = {"white": "#f2f0eb", "black": "#1a1a1a", "red": "#c0392b", "orange": "#e67e22",
         "yellow": "#f1c40f", "teal": "#16a085", "blue": "#2e6fd8", "pink": "#e88aa6", "green": "#2e8b57"}


def hex2rgb(h):
    h = NAMED.get(h, h).lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def rgb2hex(c):
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in c)


# ---------------------------------------------------------------- segmentation
def load_and_segment(path, width_mm, px_mm, n_colors, palette=None, bg_thresh=14.0, edge_fg=True):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {path}")
    h, w = img.shape[:2]
    scale = width_mm / px_mm / w
    img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    img = cv2.bilateralFilter(img, 7, 40, 5)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255.0
    lab[..., 1:] -= 128
    # background = dominant border colour, if the border is uniform
    bw = max(2, int(0.02 * min(lab.shape[:2])))  # a band, not one pixel row (scans have dark edges)
    border = np.concatenate([lab[:bw].reshape(-1, 3), lab[-bw:].reshape(-1, 3),
                             lab[:, :bw].reshape(-1, 3), lab[:, -bw:].reshape(-1, 3)])
    bgc = np.median(border, 0)
    # textured paper is still "uniform": most of the border within a modest colour distance
    full_frame = not (np.mean(np.linalg.norm(border - bgc, axis=1) < 12) > 0.8)
    if not full_frame:
        dist = np.linalg.norm(lab - bgc, axis=2)
        # chroma counts more than lightness: soft shadows on white paper are low-chroma
        dchr = np.linalg.norm(lab[..., 1:] - bgc[1:], axis=2)
        fg = (dchr > bg_thresh) | (dist > 2.2 * bg_thresh)
        if edge_fg:
            # white-on-white strips: only their shaded edges differ from the paper -> edge energy,
            # measured against the paper's own texture energy on the border band
            gray = cv2.GaussianBlur(lab[..., 0], (0, 0), 0.25 / px_mm)
            gm = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            gm = cv2.GaussianBlur(gm, (0, 0), 0.4 / px_mm)
            bmask = np.zeros(gm.shape, bool); bmask[:bw] = bmask[-bw:] = True; bmask[:, :bw] = bmask[:, -bw:] = True
            thr = np.percentile(gm[bmask], 99) * 1.3
            ed = (gm > thr).astype(np.uint8)
            kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.8 / px_mm) + 1,) * 2)
            ed = cv2.morphologyEx(ed, cv2.MORPH_CLOSE, kk)
            fg = fg | ed.astype(bool)
    else:
        fg = np.ones(lab.shape[:2], bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    X = lab[fg]
    if palette:  # forced filament colours
        cents = np.array([cv2.cvtColor(hex2rgb(p)[::-1].reshape(1, 1, 3).astype(np.uint8),
                                       cv2.COLOR_BGR2LAB)[0, 0].astype(float) for p in palette])
        cents[:, 0] *= 100 / 255.0
        cents[:, 1:] -= 128
    else:
        sub = X[np.random.default_rng(0).choice(len(X), min(len(X), 60000), replace=False)]
        # weight chroma up so similar-lightness hues separate (quilling = saturated strips)
        wts = np.array([0.6, 1.0, 1.0])
        km = KMeans(n_colors, n_init=6, random_state=0).fit(sub * wts)
        cents = km.cluster_centers_ / wts
    d = np.linalg.norm(X[:, None, :] - cents[None], axis=2)
    lab_lbl = np.full(fg.shape, -1, int)
    lab_lbl[fg] = d.argmin(1)
    # mode filter (one-hot blur + argmax) to remove speckle
    onehot = np.stack([(lab_lbl == i).astype(np.float32) for i in range(n_colors)], -1)
    onehot = cv2.GaussianBlur(onehot, (0, 0), 0.6 / px_mm)
    if onehot.ndim == 2:
        onehot = onehot[..., None]
    lbl = np.where(fg, onehot.argmax(-1), -1)
    # colours as sRGB for preview / filament suggestions
    c8 = cents.copy()
    c8[:, 0] *= 255 / 100.0
    c8[:, 1:] += 128
    rgb = cv2.cvtColor(np.clip(c8, 0, 255).astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_LAB2RGB)[0]
    order = np.argsort(-cents[:, 0])  # light -> dark, stable ordering
    remap = np.empty_like(order)
    remap[order] = np.arange(n_colors)
    lbl = np.where(lbl >= 0, remap[np.maximum(lbl, 0)], -1)
    rgb = rgb[order]
    return img, fg, lbl, [rgb2hex(c) for c in rgb], full_frame


# ---------------------------------------------------------------- curve utils
def smooth_poly(P, sigma_pts=2.0, closed=False):
    if len(P) < 5 or sigma_pts <= 0:
        return P
    from scipy.ndimage import gaussian_filter1d
    mode = "wrap" if closed else "nearest"
    Q = np.stack([gaussian_filter1d(P[:, i], sigma_pts, mode=mode) for i in range(2)], 1)
    if not closed:
        Q[0], Q[-1] = P[0], P[-1]
    return Q


def resample(P, step):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < step:
        return P
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, P[:, i]) for i in range(2)], 1)


def curl(end, tangent, side, R0, pitch, rmin=0.5, max_turns=2.25):
    """Tangent-continuous inward spiral starting at `end` heading `tangent`."""
    tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
    nrm = np.array([-tangent[1], tangent[0]]) * side
    c = end + nrm * R0
    turns = float(np.clip((R0 - rmin) / pitch, 0.6, max_turns))
    phi0 = math.atan2(end[1] - c[1], end[0] - c[0])
    n = max(12, int(turns * 48))
    ph = np.linspace(0, turns * 2 * math.pi, n)
    r = R0 - (R0 - rmin) * ph / (turns * 2 * math.pi) if turns >= 1 else R0 - 0.35 * R0 * ph / (2 * math.pi)
    ang = phi0 + side * ph
    return c + np.stack([np.cos(ang), np.sin(ang)], 1) * r[:, None]


def shape_boundary(kind, a, th):
    """Unit-minor-axis shape boundary at parameter th (major axis along +x, semi-major a)."""
    if kind == "eye":
        return np.stack([a * np.cos(th), np.sin(th) * np.abs(np.sin(th)) ** 0.45], -1)
    if kind == "tear":
        return np.stack([a * np.cos(th), 1.15 * np.sin(th) * ((1 - np.cos(th)) / 2) ** 0.75], -1)
    return np.stack([a * np.cos(th), np.sin(th)], -1)


def coil(center, R, a, ang, kind, pitch, r0=0.6):
    """Loose coil pinched into `kind`, semi-minor R, semi-major a*R, major axis angle ang."""
    c0 = {"tear": np.array([-0.38 * a, 0.0]), "eye": np.zeros(2), "round": np.zeros(2)}[kind]
    if kind == "round":
        c0 = np.array([0.18 * (a - 0.5), 0.0])  # loose coils have off-centre cores
    th = np.linspace(0, 2 * math.pi, 361)
    B = shape_boundary(kind, a, th)
    dmin = np.min(np.linalg.norm(B - c0, axis=1)) * R
    N = max(1, int((dmin - r0) / pitch))  # turns, spacing >= pitch at narrowest side
    T = np.linspace(0, 2 * math.pi * (N + 1), int(160 * (N + 1)))
    tt = np.clip(r0 / dmin + (T / (2 * math.pi * N)) * (1 - r0 / dmin), 0, 1)
    Bt = shape_boundary(kind, a, T % (2 * math.pi))
    P = (c0 + tt[:, None] * (Bt - c0)) * R
    ca, sa = math.cos(ang), math.sin(ang)
    P = P @ np.array([[ca, sa], [-sa, ca]])
    return P + center


# ---------------------------------------------------------------- skeleton tracing
def trace_skeleton(sk):
    """Skeleton bitmap -> list of (pixel polyline, end0_free, end1_free)."""
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        return [(p[0] + d[0], p[1] + d[1]) for d in nb if (p[0] + d[0], p[1] + d[1]) in pts]

    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p in pts if deg[p] != 2}
    seen_edges = set()
    paths = []
    for s in nodes:
        for q in nbrs(s):
            if (s, q) in seen_edges:
                continue
            path = [s, q]
            seen_edges.add((s, q)); seen_edges.add((q, s))
            prev, cur = s, q
            while cur not in nodes:
                nxt = [r for r in nbrs(cur) if r != prev and (cur, r) not in seen_edges]
                if not nxt:
                    break
                # prefer 4-neighbours to avoid diagonal shortcuts
                nxt.sort(key=lambda r: abs(r[0] - cur[0]) + abs(r[1] - cur[1]))
                r = nxt[0]
                seen_edges.add((cur, r)); seen_edges.add((r, cur))
                prev, cur = cur, r
                path.append(cur)
            paths.append((np.array(path, float), deg[path[0]] == 1, deg[path[-1]] == 1))
    # pure loops (no nodes)
    rest = pts - {p for P, _, _ in paths for p in map(tuple, P.astype(int).tolist())}
    while rest:
        s = rest.pop()
        loop = [s]
        cur, prev = s, None
        while True:
            nx = [r for r in nbrs(cur) if r != prev and r in rest]
            if not nx:
                break
            prev, cur = cur, nx[0]
            rest.discard(cur)
            loop.append(cur)
        if len(loop) > 8:
            paths.append((np.array(loop + [loop[0]], float), False, False))
    return paths



# ---------------------------------------------------------------- flow-field strips
def orientation_field(img_lab, px_mm, sigma_mm=1.2):
    """Per-pixel image tensor (Jxx, Jxy, Jyy), normalised, in (row, col) image frame."""
    g = [cv2.GaussianBlur(img_lab[..., i], (0, 0), 0.4 / px_mm) for i in range(3)]
    Jxx = Jxy = Jyy = 0
    for ch in g:
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        Jxx = Jxx + gx * gx; Jxy = Jxy + gx * gy; Jyy = Jyy + gy * gy
    s = sigma_mm / px_mm
    Jxx, Jxy, Jyy = [cv2.GaussianBlur(np.asarray(J, np.float32), (0, 0), s) for J in (Jxx, Jxy, Jyy)]
    tr = Jxx + Jyy + 1e-6
    return Jxx / tr, Jxy / tr, Jyy / tr, tr


def flow_fill(reg, field, px_mm, d_sep, a, rng, occ=None):
    """Evenly spaced streamlines (Jobard-Lefer) of the edge-tangent field inside reg.
    Returns list of (pts_px[x,y] float, end0_free, end1_free) in pixel coords (x=col, y=row)."""
    Jxx, Jxy, Jyy, energy = field
    dt = cv2.distanceTransform(reg, cv2.DIST_L2, 5)
    gdx = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=5); gdy = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=5)
    gn = np.sqrt(gdx ** 2 + gdy ** 2) + 1e-6
    gdx, gdy = gdx / gn, gdy / gn
    # region tensor (boundary-parallel flow) blended with the image tensor
    w = a.flow_boundary
    Txx = (1 - w) * Jxx + w * gdx * gdx; Txy = (1 - w) * Jxy + w * gdx * gdy; Tyy = (1 - w) * Jyy + w * gdy * gdy
    # tangent = minor eigenvector of the tensor (perpendicular to the gradient)
    ang = 0.5 * np.arctan2(2 * Txy, Txx - Tyy) + np.pi / 2
    tx, ty = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    H, W = reg.shape
    ds = d_sep / px_mm; dtest = a.flow_test * ds; step = 0.35 / px_mm
    cell = max(1.0, dtest)
    grid = {} if occ is None else occ
    inside = reg.astype(bool)

    win = int(2.5 * ds / step)   # own points within this arc distance are ignored (allows smooth bends, no tight loops)

    def near(p, lid, kcur):
        cx, cy = int(p[0] // cell), int(p[1] // cell)
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                for q, l, k in grid.get((i, j), ()):
                    if l == lid and abs(k - kcur) < win:
                        continue
                    if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < dtest * dtest:
                        return True
        return False

    keys = {}

    def add(p, lid, k):
        key = (int(p[0] // cell), int(p[1] // cell))
        grid.setdefault(key, []).append((p, lid, k))
        keys.setdefault(lid, set()).add(key)

    def tangent(p):
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < W and 0 <= y < H) or not inside[y, x]:
            return None
        return np.array([tx[y, x], ty[y, x]])

    def try_curl(P, at_end, lid, kend, sgn):
        """Spiral continuing the line end into free space; returns curl pts (excluding the end point) or None."""
        n = min(len(P), 10)
        if at_end:
            e, tv, ref = P[-1], P[-1] - P[-n], P[-min(len(P), 25):]
        else:
            e, tv, ref = P[0], P[0] - P[n - 1], P[:min(len(P), 25)][::-1]
        d1, d2 = ref[len(ref) // 2] - ref[0], ref[-1] - ref[len(ref) // 2]
        cr = d1[0] * d2[1] - d1[1] * d2[0]
        pref = 1 if cr > 0 else -1
        sides = [pref, -pref] if rng.random() > 0.15 else [-pref, pref]
        R0 = a.curl_max / px_mm
        while R0 * px_mm >= a.curl_min_r:
            for side in sides:
                C = curl(e, tv, side, R0, a.pitch / px_mm, rmin=0.45 / px_mm)[1:]
                ok = True
                for i, c in enumerate(C):
                    x, y = int(c[0]), int(c[1])
                    if not (0 <= x < W and 0 <= y < H) or not inside[y, x] or near(c, lid, kend + sgn * (i + 1)):
                        ok = False; break
                if ok:
                    for i, c in enumerate(C):
                        add(c, lid, kend + sgn * (i + 1))
                    return C
            R0 *= 0.8
        return None

    def integrate(p0, d0, lid, sgn):
        """Trace from p0; points are registered as we go with arc index k (sign = direction)."""
        pts, p, d, k = [], p0.copy(), d0 * sgn, 0
        while len(pts) * step < a.flow_max_len / px_mm:
            t = tangent(p)
            if t is None:
                return pts, True
            if t @ d < 0: t = -t
            t2 = tangent(p + 0.5 * step * t)
            if t2 is None:
                return pts, True
            if t2 @ t < 0: t2 = -t2
            pn = p + step * t2
            if tangent(pn) is None:
                return pts, True
            k += sgn
            if near(pn, lid, k):
                return pts, False
            add(pn, lid, k)
            pts.append(pn); d = t2; p = pn
        return pts, False

    lines = []
    # seeds: grid-jittered points, highest-energy (most structured) first, then queue offsets of new lines
    ys, xs = np.nonzero(inside)
    if len(xs) == 0:
        return lines, grid
    order = rng.permutation(len(xs))[: max(50, int(len(xs) / (ds * ds) * 2))]
    seeds = [np.array([xs[i] + 0.5, ys[i] + 0.5]) for i in order]
    queue = []
    lid = 0
    while seeds or queue:
        p0 = queue.pop() if queue else seeds.pop()
        t0 = tangent(p0)
        if t0 is None or near(p0, -1, 0):
            continue
        lid += 1
        add(p0, lid, 0)
        f, ff = integrate(p0, t0, lid, 1)
        b, bf = integrate(p0, t0, lid, -1)
        pts = b[::-1] + [p0] + f
        if len(pts) * step * px_mm < a.flow_min_len:
            # too short: unregister so the space stays free for other lines
            for key in keys.pop(lid, ()):
                grid[key] = [e for e in grid[key] if e[1] != lid]
            continue
        P = np.array(pts)
        Ps = P.copy()
        if len(P) * step * px_mm >= a.curl_min_len:
            if rng.random() < a.curl_prob:
                C = try_curl(P, True, lid, len(f), 1)
                if C is not None:
                    P = np.vstack([P, C])
            if rng.random() < a.curl_prob:
                C = try_curl(P, False, lid, -len(b), -1)
                if C is not None:
                    P = np.vstack([C[::-1], P])
        lines.append((P, bf, ff))
        P = Ps
        # new seeds at +-d_sep beside this line
        for k in range(0, len(P), max(1, int(ds / step))):
            k2 = min(k + 1, len(P) - 1); k1 = max(k2 - 1, 0)
            tv = P[k2] - P[k1]; n = np.linalg.norm(tv)
            if n < 1e-6: continue
            nv = np.array([-tv[1], tv[0]]) / n
            for s in (1, -1):
                queue.append(P[k] + s * ds * nv)
    return lines, grid

# ---------------------------------------------------------------- layout
def layout(lbl, fg, n_colors, px_mm, a, field=None):
    """Returns list of elements: dict(color, kind, pts (mm) | poly)."""
    H = lbl.shape[0]
    to_mm = lambda rc: np.stack([rc[:, 1] * px_mm, (H - 1 - rc[:, 0]) * px_mm], 1)
    els = []
    rng = np.random.default_rng(a.seed)
    side_flip = 1
    taken = np.zeros(lbl.shape, np.uint8)  # strips already placed (+ clearance), all colours
    thick_px = max(1, int(round((a.wall + 2 * a.clear) / px_mm)))

    def to_px(P):
        return np.round(np.stack([P[:, 0] / px_mm, (H - 1) - P[:, 1] / px_mm], 1)).astype(np.int32)

    def add_el(e):
        els.append(e)
        if "pts" in e:
            cv2.polylines(taken, [to_px(e["pts"])], False, 1, thick_px)
        else:
            c = e["poly"].centroid
            r = math.sqrt(e["poly"].area / math.pi) + a.clear
            cv2.circle(taken, tuple(to_px(np.array([[c.x, c.y]]))[0]), int(math.ceil(r / px_mm)), 1, -1)

    def free_mm(P, skip_mm=0.0):
        """True where points of P (mm) are on free pixels; the first skip_mm of arc is always free."""
        q = to_px(P)
        ok = np.ones(len(P), bool)
        inb = (q[:, 0] >= 0) & (q[:, 0] < taken.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < H)
        ok[~inb] = False
        ok[inb] = taken[q[inb, 1], q[inb, 0]] == 0
        if skip_mm > 0 and len(P) > 1:
            s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            ok[s_ < skip_mm] = True
        return ok

    # small colours first: subjects claim space, the dominant (background) colour fills around them
    areas = [(lbl == i).sum() for i in range(n_colors)]
    for ci in np.argsort(areas):
        ci = int(ci)
        m = ((lbl == ci) & (taken == 0)).astype(np.uint8)
        ncc, cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, ncc):
            area = stats[k, cv2.CC_STAT_AREA] * px_mm ** 2
            if area < a.min_area:
                continue
            reg = ((cc == k) & (taken == 0)).astype(np.uint8)
            if reg.sum() * px_mm ** 2 < a.min_area:
                continue
            dt = cv2.distanceTransform(reg, cv2.DIST_L2, 5) * px_mm
            thick = 2 * dt.max()
            if thick < a.thin_mm:
                # ---- scroll strips along skeleton
                sk = skeletonize(reg.astype(bool))
                for P, f0, f1 in trace_skeleton(sk):
                    Q = to_mm(P)
                    Q = resample(smooth_poly(Q, 1.5 / px_mm * 0.5), 0.25)
                    L = np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1))
                    if L < a.min_stroke and not (f0 and f1 and L > 0.6 * a.min_stroke):
                        continue
                    Q = smooth_poly(Q, 4)
                    ok = free_mm(Q)
                    if not ok.all():  # keep the longest free run
                        runs, cur = [], []
                        for j, o in enumerate(ok):
                            if o: cur.append(j)
                            elif cur: runs.append(cur); cur = []
                        if cur: runs.append(cur)
                        if not runs: continue
                        best = max(runs, key=len)
                        f0 = f0 and best[0] == 0; f1 = f1 and best[-1] == len(Q) - 1
                        Q = Q[best[0]:best[-1] + 1]
                        L = 0.25 * len(Q)
                        if L < a.min_stroke: continue
                    parts = [Q]
                    for end_free, idx in ((f1, -1), (f0, 0)):
                        if not end_free or L < a.curl_min_len:
                            continue
                        if idx == -1:
                            e, t = Q[-1], Q[-1] - Q[-min(len(Q), 8)]
                            ref = Q[-min(len(Q), 20):]
                        else:
                            e, t = Q[0], Q[0] - Q[min(len(Q) - 1, 7)]
                            ref = Q[:min(len(Q), 20)][::-1]
                        # curl toward the side the stroke already bends
                        if len(ref) > 4:
                            d1, d2 = ref[len(ref) // 2] - ref[0], ref[-1] - ref[len(ref) // 2]
                            cr = d1[0] * d2[1] - d1[1] * d2[0]
                            side = 1 if cr > 1e-3 else (-1 if cr < -1e-3 else side_flip)
                        else:
                            side = side_flip
                        side_flip *= -1
                        R0 = float(np.clip(0.22 * L, a.curl_min_r, a.curl_max))
                        C = None
                        while R0 >= a.curl_min_r and C is None:
                            for sd in (side, -side):
                                cand = curl(e, t, sd, R0, a.pitch)
                                if free_mm(cand, skip_mm=a.clear + a.wall).all():
                                    C = cand; break
                            R0 *= 0.8
                        if C is not None:
                            parts.append(C)
                    for Pp in parts:
                        add_el(dict(color=ci, kind="strip", pts=Pp))
                continue
            # ---- thick region: outline + coils
            cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cn in (cnts if a.outline else []):
                if len(cn) < 12:
                    continue
                Q = to_mm(cn[:, 0, ::-1].astype(float))
                Q = resample(smooth_poly(Q, 3, closed=True), 0.3)
                add_el(dict(color=ci, kind="outline", pts=np.vstack([Q, Q[:1]])))
            avail = cv2.erode(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                              iterations=max(1, int(round((a.wall / 2 + 0.1) / px_mm))))
            fill = "coils" if ci in a.coil_colors else a.fill
            r_max = a.coil_rmax if ci in a.coil_colors else a.r_max
            n_coils_here = 0
            r_stop = a.r_tight if fill == "coils" else a.r_coil
            for _ in range(4000 if fill != "flow" else 0):
                d = cv2.distanceTransform(avail, cv2.DIST_L2, 5) * px_mm
                if d.max() < r_stop:
                    break
                y, x = np.unravel_index(d.argmax(), d.shape)
                R = float(min(d[y, x], r_max))
                cpx = np.array([y, x], float)
                cmm = to_mm(cpx[None])[0]
                if fill == "mix" and n_coils_here >= a.max_coils_region:
                    break
                n_coils_here += 1
                if R < a.r_min:
                    # tight coil -> solid post
                    add_el(dict(color=ci, kind="dot", poly=Point(cmm).buffer(R - 0.05, 24), center=cmm))
                    cv2.circle(avail, (x, y), int(math.ceil(R / px_mm)) + 1, 0, -1)
                    continue
                # local elongation from available pixels around the centre
                win = int(3 * R / px_mm)
                y0, y1, x0, x1 = max(0, y - win), min(H, y + win + 1), max(0, x - win), min(avail.shape[1], x + win + 1)
                sub = avail[y0:y1, x0:x1].astype(bool)
                yy, xx = np.nonzero(sub)
                pts = np.stack([xx + x0 - x, -(yy + y0 - y)], 1).astype(float)  # mm-frame (y up), px units
                cov = np.cov(pts.T) if len(pts) > 5 else np.eye(2)
                ev, evec = np.linalg.eigh(cov)
                ratio = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
                ang = math.atan2(evec[1, 1], evec[0, 1])
                if ratio < 1.25:
                    kind, aspect = "round", 1.0 + 0.1 * rng.random()
                else:
                    kind = "tear" if rng.random() < a.tear_frac else "eye"
                    aspect = min(ratio, 2.4)
                    # tip toward the side with more free space
                    proj = pts @ np.array([math.cos(ang), math.sin(ang)])
                    if np.mean(proj) < 0:
                        ang += math.pi
                # shrink until the shape fits the available mask
                while True:
                    th = np.linspace(0, 2 * math.pi, 120)
                    B = shape_boundary(kind, aspect, th)
                    if kind == "round":
                        B = B * 1.0
                    ca, sa = math.cos(ang), math.sin(ang)
                    Bw = (B * R) @ np.array([[ca, sa], [-sa, ca]]) + cmm
                    poly = (np.stack([(H - 1) - Bw[:, 1] / px_mm, Bw[:, 0] / px_mm], 1))
                    rr = np.clip(np.round(poly[:, 0]).astype(int), 0, H - 1)
                    cc2 = np.clip(np.round(poly[:, 1]).astype(int), 0, avail.shape[1] - 1)
                    inside = avail[rr, cc2].mean()
                    if inside > 0.97 or aspect <= 1.05:
                        break
                    aspect = max(1.0, aspect - 0.2)
                    if aspect <= 1.05:
                        kind = "round"
                P = coil(cmm, R, aspect, ang, kind, a.pitch)
                add_el(dict(color=ci, kind=kind, pts=P, center=cmm, R=R * max(aspect, 1.0)))
                mask_poly = np.round(np.stack([Bw[:, 0] / px_mm, (H - 1) - Bw[:, 1] / px_mm], 1)).astype(np.int32)
                cv2.fillPoly(avail, [mask_poly], 0)
                cv2.polylines(avail, [mask_poly], True, 0, max(1, int(round((a.gap + a.flow_sep * 0.5) / px_mm))))
            if fill in ("flow", "mix") and field is not None:
                lines, _ = flow_fill((avail & (taken == 0)).astype(np.uint8), field, px_mm, a.flow_sep, a, rng)
                for P, _, _ in lines:
                    Q = np.stack([P[:, 0] * px_mm, (H - 1 - P[:, 1]) * px_mm], 1)
                    add_el(dict(color=ci, kind="flow", pts=smooth_poly(Q, 2)))
    return els


# ---------------------------------------------------------------- geometry
def element_geom(e, wall):
    if "poly" in e:
        return e["poly"]
    P = e["pts"]
    if len(P) < 2:
        return None
    wall = e.get("wall", wall)   # per-element strip width (dense swirls can be thinner)
    return LineString(P).simplify(0.02).buffer(wall / 2, quad_segs=4, cap_style="round", join_style="round")


KIND_W = {"outline": 0.85, "dot": 0.75, "round": 0.7, "tear": 0.7, "eye": 0.7, "strip": 0.6, "flow": 0.4}


def assign_heights(els, lum, px_mm, a, bg_color=None):
    """Per-element strip height (mm above the plate). lum: image lightness 0..1 at px resolution."""
    rng = np.random.default_rng(a.seed + 7)
    H, W = lum.shape
    for e in els:
        if a.relief == "flat":
            e["h"], e["dome"] = a.height, 0.0
            continue
        if "pts" in e:
            P = e["pts"]
        else:
            P = np.array([e["center"]])
        r = np.clip(np.round((H - 1) - P[:, 1] / px_mm).astype(int), 0, H - 1)
        c = np.clip(np.round(P[:, 0] / px_mm).astype(int), 0, W - 1)
        L = float(lum[r, c].mean())
        t = KIND_W.get(e["kind"], 0.6)
        if bg_color is not None and e["color"] == bg_color:
            t *= a.h_bg
        t += a.h_lum * (L - 0.5) + rng.normal(0, a.h_jitter)
        e["h"] = a.h_min + (a.h_max - a.h_min) * float(np.clip(t, 0, 1))
        e["dome"] = a.h_dome if e["kind"] in ("round", "tear", "eye") else 0.0


def quant(h, step):
    return round(round(h / step) * step, 3)


def element_pieces(e, wall, step):
    """[(geometry, height)]; domed coils are split into runs of equal quantised height (rising inward)."""
    if "poly" in e:
        return [(e["poly"], quant(e["h"], step))]
    P = e["pts"]
    if len(P) < 2:
        return []
    if e.get("dome", 0) <= 0 or "center" not in e:
        return [(element_geom(e, wall), quant(e["h"], step))]
    rr = np.linalg.norm(P - e["center"], axis=1) / max(e["R"], 1e-6)
    hq = np.array([quant(e["h"] + e["dome"] * (1 - min(1.0, v)), step) for v in rr])
    out, start = [], 0
    for i in range(1, len(P) + 1):
        if i == len(P) or hq[i] != hq[start]:
            seg = P[max(0, start - 1):i]  # overlap one point so runs stay joined
            if len(seg) >= 2:
                out.append((LineString(seg).buffer(wall / 2, quad_segs=4), float(hq[start])))
            start = i
    return out


def build_geometry(els, lbl, fg, px_mm, n_colors, a):
    """Returns groups {colour: [(geom, h), ...]} (disjoint), union per colour, base plate."""
    raw = {}
    for e in els:
        for g, h in element_pieces(e, a.wall, a.h_step):
            if g is not None and not g.is_empty:
                raw.setdefault((e["color"], h), []).append(g)
    grp = {k: unary_union(v).buffer(0) for k, v in raw.items()}
    # within a colour the taller strip wins where pieces overlap
    for ci in range(n_colors):
        keys = sorted([k for k in grp if k[0] == ci], key=lambda k: -k[1])
        acc = Polygon()
        for k in keys:
            g = grp[k].difference(acc)
            acc = unary_union([acc, grp[k]])
            grp[k] = g
    shapes = [unary_union([g for k, g in grp.items() if k[0] == ci]) if any(k[0] == ci for k in grp) else Polygon()
              for ci in range(n_colors)]
    # cross-colour overlaps: same priority as layout (smaller colour areas placed first win)
    order = list(np.argsort([(lbl == i).sum() for i in range(n_colors)]))
    for oi, i in enumerate(order):
        higher = unary_union([shapes[j] for j in order[:oi]]) if oi else Polygon()
        if higher.is_empty:
            continue
        for k in [k for k in grp if k[0] == i]:
            grp[k] = grp[k].difference(higher)
        shapes[i] = shapes[i].difference(higher)
    groups = {ci: sorted([(grp[k].buffer(0), k[1]) for k in grp if k[0] == ci and not grp[k].is_empty], key=lambda t: t[1])
              for ci in range(n_colors)}
    shapes = [s.buffer(0) for s in shapes]
    # backing plate
    base = Polygon()
    if a.base != "none":
        strips_all = unary_union([s for s in shapes if not s.is_empty])
        if a.base_shape == "rect":
            b = strips_all.bounds
            base = Polygon([(b[0] - 3, b[1] - 3), (b[2] + 3, b[1] - 3), (b[2] + 3, b[3] + 3), (b[0] - 3, b[3] + 3)])
        else:
            base = strips_all.buffer(a.base_margin, quad_segs=6).buffer(-a.base_margin * 0.5, quad_segs=6)
            base = base.buffer(0)
            if a.base_fill_holes:
                polys = list(base.geoms) if isinstance(base, MultiPolygon) else [base]
                base = unary_union([Polygon(p.exterior) for p in polys])
            if isinstance(base, MultiPolygon) and len(base.geoms) > 1:
                big = max(base.geoms, key=lambda p: p.area)
                keep = [p for p in base.geoms if p.area > 0.02 * big.area]
                base = unary_union(keep)
        base = base.simplify(0.05)
    return groups, shapes, base


def poly_list(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 0.02]


def extrude_union(pieces):
    """One manifold solid per colour: every (polygon, z0, z1) extruded and boolean-unioned (manifold3d), so the
    part has no stacked/touching duplicate faces (the slicer flags those as mesh errors)."""
    import trimesh
    import manifold3d as mf
    sols = []
    for g, z0, z1 in pieces:
        if z1 - z0 <= 1e-6:
            continue
        # tiny overlap so pieces that only touch (edge to edge, face to face) fuse instead of meeting at a seam
        g = g.buffer(0.01, join_style="mitre")
        z0, z1 = z0 - (0.01 if z0 > 0.001 else 0.0), z1 + 0.01
        for p in poly_list(g):
            loops = [np.asarray(p.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in p.interiors]
            loops = [l[::-1] if (i == 0) != (_signed_area(l) > 0) else l for i, l in enumerate(loops)]
            cs = mf.CrossSection([l.astype(np.float64) for l in loops], mf.FillRule.EvenOdd)
            if cs.area() <= 1e-6:
                continue
            sols.append(cs.extrude(z1 - z0).translate((0.0, 0.0, z0)))
    if not sols:
        return None
    u = mf.Manifold.batch_boolean(sols, mf.OpType.Add)
    mesh = u.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


def _signed_area(l):
    x, y = l[:, 0], l[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def extrude(g, z0, z1):
    import trimesh
    ms = []
    for p in poly_list(g):
        try:
            m = trimesh.creation.extrude_polygon(p, z1 - z0, engine="manifold")
        except Exception:
            m = trimesh.creation.extrude_polygon(p, z1 - z0)
        m.apply_translation([0, 0, z0])
        ms.append(m)
    if not ms:
        return None
    return trimesh.util.concatenate(ms)


# ---------------------------------------------------------------- 3MF (Bambu multi-part)
def write_bambu_3mf(path, parts, names, extruders, center_xy=(128.0, 128.0), project_settings=None):
    """parts: list of trimesh (same object frame). One object, one part per filament."""
    import trimesh
    allv = np.vstack([p.vertices for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    off = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    sub = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
           'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">',
           ' <metadata name="BambuStudio:3mfVersion">1</metadata>', ' <resources>']
    for i, m in enumerate(parts):
        v = m.vertices - off
        sub.append(f'  <object id="{i + 1}" p:UUID="{uuid.uuid4()}" type="model">\n   <mesh>\n    <vertices>')
        sub.append("\n".join(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v))
        sub.append('    </vertices>\n    <triangles>')
        sub.append("\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces))
        sub.append('    </triangles>\n   </mesh>\n  </object>')
    sub.append(' </resources>\n <build/>\n</model>')
    oid = len(parts) + 1
    comps = "\n".join(f'    <component p:path="/3D/Objects/object_1.model" objectid="{i + 1}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
                      for i in range(len(parts)))
    main = f'''<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">
 <metadata name="Application">BambuStudio-02.08.02.61</metadata>
 <metadata name="BambuStudio:3mfVersion">1</metadata>
 <resources>
  <object id="{oid}" p:UUID="{uuid.uuid4()}" type="model">
   <components>
{comps}
   </components>
  </object>
 </resources>
 <build p:UUID="{uuid.uuid4()}">
  <item objectid="{oid}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {center_xy[0]:.3f} {center_xy[1]:.3f} 0" printable="1"/>
 </build>
</model>
'''
    cfg = ['<?xml version="1.0" encoding="UTF-8"?>', '<config>', f'  <object id="{oid}">',
           '    <metadata key="name" value="quilling"/>', f'    <metadata key="extruder" value="{extruders[0]}"/>']
    # per-object process settings: Bambu Studio keeps these whatever process preset the GUI loads
    # (without them it re-applies its system preset: classic walls + no thin-wall detection -> broken coils)
    cfg += [f'    <metadata key="{k}" value="{v}"/>' for k, v in OBJECT_OVERRIDES.items()]
    for i, (n, e) in enumerate(zip(names, extruders)):
        cfg += [f'    <part id="{i + 1}" subtype="normal_part">', f'      <metadata key="name" value="{n}"/>',
                '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>',
                f'      <metadata key="extruder" value="{e}"/>', '    </part>']
    cfg += ['  </object>', '  <plate>', '    <metadata key="plater_id" value="1"/>', '    <metadata key="locked" value="false"/>',
            '    <model_instance>', f'      <metadata key="object_id" value="{oid}"/>',
            '      <metadata key="instance_id" value="0"/>', '      <metadata key="identify_id" value="1"/>',
            '    </model_instance>', '  </plate>', '</config>']
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                   ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                   ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
                   ' <Default Extension="png" ContentType="image/png"/>\n</Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                   ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>')
        z.writestr("3D/_rels/3dmodel.model.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                   ' <Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>')
        z.writestr("3D/3dmodel.model", main)
        z.writestr("3D/Objects/object_1.model", "\n".join(sub))
        z.writestr("Metadata/model_settings.config", "\n".join(cfg))
        if project_settings is not None:
            z.writestr("Metadata/project_settings.config", json.dumps(project_settings, indent=4))


# ---------------------------------------------------------------- preview
def preview(path, groups, base, colors, base_color, title="", h_rng=(0, 1)):
    """Top view; taller strips drawn later, lighter and with a longer shadow."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    def patch(p, fc, ec="none", lw=0, z=1):
        verts, codes = [], []
        for ring in [p.exterior] + list(p.interiors):
            c = np.asarray(ring.coords)
            verts += c.tolist(); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(c) - 2) + [MPath.CLOSEPOLY]
        return PathPatch(MPath(verts, codes), fc=fc, ec=ec, lw=lw, zorder=z)

    items = [(h, ci, g) for ci, lst in groups.items() for g, h in lst]
    allg = unary_union([g for _, _, g in items] + ([base] if not base.is_empty else []))
    b = allg.bounds
    W, Hh = b[2] - b[0], b[3] - b[1]
    fig, ax = plt.subplots(figsize=(10, 10 * Hh / max(W, 1)), dpi=150)
    for p in poly_list(base):
        ax.add_patch(patch(p, base_color, z=0))
    lo, hi_ = h_rng
    for h, ci, g in sorted(items, key=lambda t: t[0]):
        f = (h - lo) / max(hi_ - lo, 1e-6)
        rgb = hex2rgb(colors[ci]) / 255
        fc = tuple(rgb * (0.75 + 0.25 * f) + (1 - (0.75 + 0.25 * f)) * 0 + 0.30 * f * (1 - rgb))
        ec = tuple(np.minimum(1, rgb * 0.55 + 0.45))
        off = 0.08 * h
        for p in poly_list(g):
            ax.add_patch(patch(affinity.translate(p, off, -off), (0, 0, 0, 0.35), z=1 + 2 * h))
            ax.add_patch(patch(p, fc, ec=ec, lw=0.25, z=2 + 2 * h))
    ax.set_xlim(b[0] - 2, b[2] + 2); ax.set_ylim(b[1] - 2, b[3] + 2)
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    fig.savefig(path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def relief_render(path, groups, base, colors, base_color, base_h, res=0.1):
    """Low-angle hillshade of the printed height field, coloured by filament (shows the relief)."""
    allg = unary_union([g for lst in groups.values() for g, _ in lst] + ([base] if not base.is_empty else []))
    x0, y0, x1, y1 = allg.bounds
    W, H = int((x1 - x0) / res) + 4, int((y1 - y0) / res) + 4
    Z = np.zeros((H, W), np.float32)
    C = np.zeros((H, W, 3), np.float32) + 1.0

    def fill(g, z, rgb):
        for p in poly_list(g):
            rings = [np.asarray(p.exterior.coords)] + [np.asarray(r.coords) for r in p.interiors]
            pts = [np.round(np.stack([(r[:, 0] - x0) / res + 2, (y1 - r[:, 1]) / res + 2], 1)).astype(np.int32) for r in rings]
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, pts[:1], 1)
            for q in pts[1:]:
                cv2.fillPoly(m, [q], 0)
            sel = (m > 0) & (z > Z)
            Z[sel] = z; C[sel] = rgb

    if not base.is_empty:
        fill(base, base_h, hex2rgb(base_color) / 255)
    items = sorted([(h, ci, g) for ci, lst in groups.items() for g, h in lst], key=lambda t: t[0])
    for h, ci, g in items:
        fill(g, base_h + h, hex2rgb(colors[ci]) / 255)
    # hillshade, sun from upper-left at 35 deg elevation, plus cast shadows
    gy, gx = np.gradient(Z, res)
    az, el = math.radians(135), math.radians(35)
    lx, ly, lz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
    n = np.sqrt(gx ** 2 + gy ** 2 + 1)
    shade = np.clip((-gx * lx + gy * ly + lz) / n, 0, 1)
    # cast shadow: march toward the light
    sh = np.ones_like(Z)
    dx, dy = -math.cos(az), math.sin(az)  # image coords toward light (y down)
    tan_el = math.tan(el)
    for k in range(1, int(10 / res / 3)):
        d = 3 * k
        sx, sy = int(round(dx * d)), int(round(dy * d))
        Zs = np.full_like(Z, -1)
        ys0, ys1 = max(0, -sy), min(H, H - sy); xs0, xs1 = max(0, -sx), min(W, W - sx)
        Zs[ys0:ys1, xs0:xs1] = Z[ys0 + sy:ys1 + sy, xs0 + sx:xs1 + sx]
        sh = np.minimum(sh, np.where(Zs - Z > d * res * tan_el, 0.55, 1.0))
    # strip tops slightly brighter by height (ambient occlusion-ish)
    ao = 0.75 + 0.25 * np.clip(Z / max(Z.max(), 1e-6), 0, 1)
    img = C * (0.35 + 0.75 * shade[..., None]) * sh[..., None] * ao[..., None]
    img = np.clip(img, 0, 1)
    cv2.imwrite(path, (img[..., ::-1] * 255).astype(np.uint8))


# ---------------------------------------------------------------- slicing
BAMBU = os.environ.get("BAMBU_STUDIO", os.path.expanduser("~/bambu/squashfs-root/AppRun"))  # Bambu Studio AppImage, extracted
PRESETS = os.environ.get("QUILL_PRESETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets"))  # P1S machine/process/filament
HERE = os.path.dirname(os.path.abspath(__file__))


def bambu_cli(args, log):
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0",
           "nice", "-n", "10", "xvfb-run", "-a", BAMBU] + args
    with open(log, "w") as lg:
        return subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT)


def project_template(n_fil):
    """Bambu CLI segfaults on a 3MF without an n-filament project config: make one once by letting the
    CLI export a 3MF for a dummy cube with n stock filaments, and cache its project_settings.config."""
    path = os.path.join(HERE, "templates", f"p1s_{n_fil}fil_project_settings.json")
    if os.path.exists(path):
        return json.load(open(path))
    import trimesh, tempfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "templates")) as td:
        stl = os.path.join(td, "cube.stl")
        trimesh.creation.box((10, 10, 2)).export(stl)
        fil = f"{PRESETS}/filament_p1s.json"
        bambu_cli(["--load-settings", f"{PRESETS}/machine_p1s.json;{PRESETS}/p_nosup.json",
                   "--load-filaments", ";".join([fil] * n_fil), "--arrange", "1", "--slice", "0",
                   "--export-3mf", "tpl.3mf", "--outputdir", td, stl], os.path.join(td, "log"))
        with zipfile.ZipFile(os.path.join(td, "tpl.3mf")) as z:
            d = json.loads(z.read("Metadata/project_settings.config"))
    json.dump(d, open(path, "w"), indent=1)
    return d


def flush_matrix(hexes, base=110.0):
    """Purge volume (mm^3) from colour i to j: more when going dark -> light (Bambu GUI auto-calc is similar)."""
    n = len(hexes)
    L = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in (hex2rgb(h) / 255 for h in hexes)]
    M = []
    for i in range(n):
        for j in range(n):
            if i == j:
                M.append("0")
            else:
                d = max(0.0, L[j] - L[i])
                M.append(str(int(round(base + 380 * d))))
    return M


OBJECT_OVERRIDES = {"wall_generator": "arachne", "detect_thin_wall": "1", "wall_loops": "2",
                    "sparse_infill_density": "15%", "top_shell_layers": "3", "bottom_shell_layers": "3",
                    "brim_type": "no_brim", "enable_support": "0", "min_bead_width": "85%", "min_feature_size": "25%"}

PROCESS_OVERRIDES = {"wall_generator": "arachne", "enable_support": "0", "wall_loops": "2",
                     "sparse_infill_density": "15%", "detect_thin_wall": "1", "enable_prime_tower": "1",
                     "brim_type": "no_brim", "top_shell_layers": "3", "bottom_shell_layers": "3"}


def process_settings(layer_h):
    proc = json.load(open(f"{PRESETS}/p_nosup.json"))
    proc.update(PROCESS_OVERRIDES)
    proc.update({"layer_height": str(layer_h), "initial_layer_print_height": str(layer_h)})
    return proc


PROFILES = os.path.join(os.path.dirname(BAMBU), "resources/profiles/BBL/filament")  # system filament presets
FIL_KINDS = {  # slot filament kinds -> Bambu system profile overlaid on the flattened PLA Basic P1S preset
    "pla": None,
    "wood": ("Bambu PLA Wood @base.json", "Bambu PLA Wood @BBL X1C.json", "Bambu PLA Wood @BBL X1C", "GFA16"),
}


def filament_preset(kind="pla", colour=None):
    """Flattened filament preset for the P1S 0.4: PLA Basic, or PLA Basic overlaid with another Bambu
    system profile (e.g. PLA Wood: 18 mm^3/s, flow 0.98, wood retraction/cut settings, density 1.21)."""
    f = json.load(open(f"{PRESETS}/filament_p1s.json"))
    spec = FIL_KINDS.get(kind or "pla")
    if spec:
        for fn in spec[:2]:
            for k, v in json.load(open(os.path.join(PROFILES, fn))).items():
                if k in ("type", "inherits", "from", "instantiation", "include", "compatible_printers", "setting_id"):
                    continue
                if isinstance(v, list) and isinstance(f.get(k), list) and len(v) < len(f[k]):
                    v = v + [v[-1]] * (len(f[k]) - len(v))
                f[k] = v
        f["name"] = spec[2]; f["filament_settings_id"] = [spec[2]]; f["filament_id"] = spec[3]
    if colour:
        f["default_filament_colour"] = [colour]; f["filament_colour"] = [colour]
    return f


def project_settings(fil_hex, layer_h, kinds=None):
    d = project_template(len(fil_hex))
    d = json.loads(json.dumps(d))
    for i, kd in enumerate(kinds or []):
        if FIL_KINDS.get(kd):
            fp = filament_preset(kd)
            for k, v in fp.items():
                if isinstance(d.get(k), list) and len(d[k]) == len(fil_hex) and isinstance(v, list) and v and v[0] != "nil":
                    d[k][i] = v[0]
            d["filament_settings_id"][i] = fp["name"]
            d["filament_ids"][i] = fp["filament_id"]
    d["filament_colour"] = list(fil_hex)
    d["flush_volumes_matrix"] = flush_matrix(fil_hex)
    d.update(PROCESS_OVERRIDES)
    d.update({"layer_height": str(layer_h), "initial_layer_print_height": str(layer_h)})
    # tell the GUI these differ from its system process preset, so it keeps them instead of resetting
    dts = list(d.get("different_settings_to_system") or [""] * (2 + len(fil_hex)))
    dts[0] = ";".join(sorted(set(PROCESS_OVERRIDES) | {"layer_height", "initial_layer_print_height"}))
    d["different_settings_to_system"] = dts
    return d


def slice_bambu(threemf, outdir, n_fil, colors_hex, layer_h, kinds=None):
    """Bambu Studio CLI (P1S 0.4, PLA Basic per slot, prime tower) -> outdir/plate_1.gcode."""
    os.makedirs(outdir, exist_ok=True)
    mp = os.path.join(outdir, "machine.json"); pp = os.path.join(outdir, "process.json")
    json.dump(json.load(open(f"{PRESETS}/machine_p1s.json")), open(mp, "w"), indent=1)
    json.dump(process_settings(layer_h), open(pp, "w"), indent=1)
    fps = []
    for i in range(n_fil):
        f = filament_preset((kinds or [None] * n_fil)[i], colors_hex[i])
        fp = os.path.join(outdir, f"filament_{i + 1}.json"); json.dump(f, open(fp, "w"), indent=1); fps.append(fp)
    rc = bambu_cli(["--load-settings", f"{mp};{pp}", "--load-filaments", ";".join(fps),
                    "--curr-bed-type", "Textured PEI Plate", "--arrange", "1", "--slice", "0",
                    "--export-3mf", "sliced.gcode.3mf", "--outputdir", outdir, os.path.abspath(threemf)],
                   os.path.join(outdir, "cli.log"))
    res = os.path.join(outdir, "result.json")
    r = json.load(open(res)) if os.path.exists(res) else {}
    return rc, r


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("out")
    ap.add_argument("--width", type=float, default=150, help="artwork width mm")
    ap.add_argument("--px", type=float, default=0.2, help="processing resolution mm/px")
    ap.add_argument("--colors", type=int, default=3, help="strip colours (base plate adds one filament)")
    ap.add_argument("--palette", default="", help="comma list of strip filament colours (hex/name) to snap to")
    ap.add_argument("--base", default="auto", help="backing plate colour (hex/name); 'auto' = white for cut-out "
                    "subjects, most common colour (shared slot) for full-frame pictures; 'none' = free-standing")
    ap.add_argument("--base-shape", default="auto", choices=["auto", "silhouette", "rect"])
    ap.add_argument("--fill", default="mix", choices=["mix", "flow", "coils"],
                    help="thick regions: flow strips along image structure (+ big coils in mix), or packed coils")
    ap.add_argument("--flow-sep", type=float, default=1.8, help="spacing between flow strips mm")
    ap.add_argument("--flow-test", type=float, default=0.55, help="strip stops when closer than this * sep")
    ap.add_argument("--flow-boundary", type=float, default=0.25, help="0 = follow image edges, 1 = follow region outline")
    ap.add_argument("--flow-min-len", type=float, default=5.0)
    ap.add_argument("--flow-max-len", type=float, default=120.0)
    ap.add_argument("--curl-prob", type=float, default=0.8)
    ap.add_argument("--curl-min-r", type=float, default=1.3)
    ap.add_argument("--r-coil", type=float, default=3.0, help="mix: coils only where a disc this big fits")
    ap.add_argument("--max-coils-region", type=int, default=12)
    ap.add_argument("--outline", type=int, default=1)
    ap.add_argument("--coil-colors", default="", help="comma list of colour indices (1 = lightest) filled with packed coils, e.g. blossoms")
    ap.add_argument("--coil-rmax", type=float, default=3.5, help="max coil radius in --coil-colors regions")
    ap.add_argument("--edge-fg", type=int, default=1, help="count shaded strip edges as foreground (white-on-white)")
    ap.add_argument("--share-tol", type=float, default=45.0, help="RGB distance under which a strip colour reuses the plate slot")
    ap.add_argument("--clear", type=float, default=0.35, help="clearance kept around placed strips mm")
    ap.add_argument("--base-margin", type=float, default=2.5)
    ap.add_argument("--base-fill-holes", type=int, default=1)
    ap.add_argument("--base-h", type=float, default=0.8, help="plate thickness mm")
    ap.add_argument("--height", type=float, default=5.0, help="strip height mm when --relief flat")
    ap.add_argument("--relief", default="auto", choices=["auto", "flat"], help="auto = varied strip heights for texture")
    ap.add_argument("--h-min", type=float, default=2.5, help="lowest strip mm (auto relief)")
    ap.add_argument("--h-max", type=float, default=8.0, help="tallest strip mm (auto relief)")
    ap.add_argument("--h-lum", type=float, default=0.5, help="lighter image areas stand taller by this weight")
    ap.add_argument("--h-bg", type=float, default=0.6, help="height factor for background-colour strips")
    ap.add_argument("--h-jitter", type=float, default=0.07, help="random per-strip height variation (0-1 scale)")
    ap.add_argument("--h-dome", type=float, default=2.0, help="coil centres rise this much mm above their rim")
    ap.add_argument("--h-step", type=float, default=0.4, help="height quantum mm (multiple of layer height)")
    ap.add_argument("--wall", type=float, default=0.5, help="strip thickness mm (one line w/ 0.4 nozzle)")
    ap.add_argument("--pitch", type=float, default=1.3, help="coil turn spacing mm")
    ap.add_argument("--gap", type=float, default=0.0, help="gap between packed coils mm")
    ap.add_argument("--thin-mm", type=float, default=3.0, help="regions thinner than this become scroll strips")
    ap.add_argument("--r-min", type=float, default=1.8, help="smaller fill spots become tight-coil posts")
    ap.add_argument("--r-tight", type=float, default=0.8)
    ap.add_argument("--r-max", type=float, default=7.0)
    ap.add_argument("--tear-frac", type=float, default=0.6)
    ap.add_argument("--min-area", type=float, default=3.0, help="drop colour specks below mm^2")
    ap.add_argument("--min-stroke", type=float, default=4.0)
    ap.add_argument("--curl-min-len", type=float, default=7.0)
    ap.add_argument("--curl-max", type=float, default=4.0)
    ap.add_argument("--layer-h", type=float, default=0.2)
    ap.add_argument("--slice", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.coil_colors = {int(c) - 1 for c in a.coil_colors.split(",") if c.strip()}

    palette = [p.strip() for p in a.palette.split(",") if p.strip()] or None
    n_colors = len(palette) if palette else a.colors
    n_fil = n_colors + (0 if a.base in ("none", "auto") else 1)
    if n_fil > 4:
        sys.exit(f"{n_fil} filaments > 4 (AMS): lower --colors or use --base none")
    img, fg, lbl, cols, full_frame = load_and_segment(a.image, a.width, a.px, n_colors, palette, edge_fg=bool(a.edge_fg))
    shared_base = None
    if a.base not in ("none", "auto"):
        # a strip colour that matches the plate shares its AMS slot (e.g. white strips on a white plate)
        bl = hex2rgb(a.base)
        dif = [np.linalg.norm(hex2rgb(c) - bl) for c in cols]
        if min(dif) < a.share_tol:
            shared_base = int(np.argmin(dif))
    if a.base == "auto":
        if full_frame:
            areas = [(lbl == i).sum() for i in range(n_colors)]
            shared_base = int(np.argmax(areas))
        else:
            a.base = "white"
            dif = [np.linalg.norm(hex2rgb(c) - hex2rgb("white")) for c in cols]
            if min(dif) < a.share_tol:
                shared_base = int(np.argmin(dif))
    if a.base_shape == "auto":
        a.base_shape = "rect" if full_frame else "silhouette"
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    field = orientation_field(lab, a.px)
    if palette:
        cols = [rgb2hex(hex2rgb(p)) for p in palette]
    # segmentation preview
    seg = np.full(lbl.shape + (3,), 255, np.uint8)
    for i, c in enumerate(cols):
        seg[lbl == i] = hex2rgb(c)[::-1]
    cv2.imwrite(os.path.join(a.out, "segmentation.png"), seg)

    els = layout(lbl, fg, n_colors, a.px, a, field)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 255.0
    lum = cv2.GaussianBlur(lum, (0, 0), 1.0 / a.px)
    assign_heights(els, lum, a.px, a, bg_color=shared_base if full_frame else None)
    groups, shapes, base = build_geometry(els, lbl, fg, a.px, n_colors, a)
    hs = [h for lst in groups.values() for _, h in lst]
    if shared_base is not None:
        base_hex = cols[shared_base] = rgb2hex(hex2rgb(a.base)) if a.base not in ("none", "auto") else cols[shared_base]
    else:
        base_hex = rgb2hex(hex2rgb(a.base)) if a.base != "none" else None
    counts = {}
    for e in els:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    print("elements:", counts)
    preview(os.path.join(a.out, "preview.png"), groups, base, cols, base_hex or "#ffffff",
            f"{len(els)} elements  " + "  ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            + f"   strip height {min(hs):.1f}-{max(hs):.1f} mm", h_rng=(min(hs), max(hs)))

    relief_render(os.path.join(a.out, "relief.png"), groups, base, cols, base_hex or "#ffffff",
                  0.0 if a.base == "none" else a.base_h)
    z0 = 0.0 if a.base == "none" else a.base_h
    parts, names, hexes, ext = [], [], [], []
    slots = {}  # colour index -> AMS slot
    if a.base != "none":
        parts.append(extrude(base, 0, a.base_h)); names.append("base"); hexes.append(base_hex)
        slots["base"] = 1; ext.append(1)
        if shared_base is not None:
            slots[shared_base] = 1
    import trimesh
    for i in range(n_colors):
        ms = [extrude(g, z0, z0 + h) for g, h in groups.get(i, [])]
        ms = [m for m in ms if m is not None]
        if not ms:
            continue
        m = trimesh.util.concatenate(ms)
        if i not in slots:
            slots[i] = max(slots.values(), default=0) + 1
        parts.append(m); names.append(f"strips_{i + 1}"); hexes.append(cols[i]); ext.append(slots[i])
    for m, n in zip(parts, names):
        m.export(os.path.join(a.out, f"{n}.stl"))
    slot_hex = {}
    for e, h in zip(ext, hexes):
        slot_hex.setdefault(e, h)
    fil_hex = [slot_hex[k] for k in sorted(slot_hex)]
    allv = np.vstack([p.vertices for p in parts])
    span = allv.max(0) - allv.min(0)
    if span[0] > 256 or span[1] > 256:
        print(f"WARNING: {span[0]:.0f} x {span[1]:.0f} mm exceeds the 256 mm bed")
    tmf = os.path.join(a.out, "quilling.3mf")
    write_bambu_3mf(tmf, parts, names, ext, center_xy=(128.0, 128.0),
                    project_settings=project_settings(fil_hex, a.layer_h) if os.path.exists(BAMBU) else None)
    info = dict(strip_height_mm=[round(min(hs), 2), round(max(hs) + (a.h_dome if a.relief == "auto" else 0), 2)], size_mm=[round(float(v), 1) for v in span], filaments=[dict(slot=e, part=n, color=h) for e, n, h in zip(ext, names, hexes)],
                elements=counts, args={k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(a).items()})
    if a.slice:
        rc, r = slice_bambu(tmf, os.path.join(a.out, "slice"), len(fil_hex), fil_hex, a.layer_h)
        info["slice"] = dict(rc=rc, result=r.get("error_string"))
        gc = [f for f in os.listdir(os.path.join(a.out, "slice")) if f.endswith(".gcode")]
        if gc:
            g = os.path.join(a.out, "slice", gc[0])
            for line in open(g, errors="ignore"):
                if line.startswith("; total filament weight") or line.startswith("; model printing time") \
                        or line.startswith("; total filament change") or line.startswith("; total layer number"):
                    info["slice"][line[2:].split(":")[0].split("[")[0].strip()] = line.split(":", 1)[1].strip()
            info["slice"]["gcode"] = g
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- how many colours does the image have
def count_colors(lab, kmax=4, min_share=0.004, min_de=12.0, mix_de=8.0, seed=0, verbose=True):
    """Number of distinct colours (1..kmax) in a Lab image.  k-means for k = 1..kmax; k is accepted when every
    centre holds >= min_share of the pixels, centres are >= min_de apart, and no centre is a blend of two others
    (anti-aliased edges between black ink and white paper give greys that are not a colour of their own)."""
    from sklearn.cluster import KMeans
    X = lab.reshape(-1, 3)
    X = X[np.random.default_rng(seed).choice(len(X), min(len(X), 60000), replace=False)]
    w = np.array([0.7, 1.0, 1.0])
    best = 1
    for k in range(2, kmax + 1):
        km = KMeans(k, n_init=6, random_state=seed).fit(X * w)
        C = km.cluster_centers_ / w
        share = np.bincount(km.labels_, minlength=k) / len(X)
        ok = share.min() >= min_share
        D = np.linalg.norm(C[:, None] - C[None], axis=2) + np.eye(k) * 1e9
        ok &= D.min() >= min_de
        for i in range(k):  # blend test: distance from centre i to every segment between two other centres
            for j in range(k):
                for l in range(j + 1, k):
                    if i in (j, l):
                        continue
                    ab = C[l] - C[j]
                    t = np.clip(np.dot(C[i] - C[j], ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
                    if np.linalg.norm(C[j] + t * ab - C[i]) < mix_de:
                        ok = False
        if verbose:
            print(f"  colours k={k}: share min {share.min():.3f}, min dE {D.min():.1f} -> {'ok' if ok else 'no'}")
        if ok:
            best = k
    return best


# ---------------------------------------------------------------- filament palettes
BASIC_COLORS = {  # plain PLA filament colours
    "white": "#ffffff", "black": "#1a1a1a", "gray": "#8e9089", "red": "#c12e1f", "orange": "#ff6a13",
    "yellow": "#f4ee2a", "green": "#00ae42", "blue": "#0a2989", "purple": "#5e43b7", "pink": "#f55a74",
    "brown": "#9d432c", "turquoise": "#00b1b7", "sakura pink": "#e8afcf",
}


def palette_spec(spec):
    """'basic' -> the basic filament colours; 'a,b,...' hex or basic names -> that list; '' -> None."""
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec == "basic":
        return list(BASIC_COLORS.values())
    return [BASIC_COLORS.get(t.strip().lower(), t.strip()) for t in spec.split(",") if t.strip()]


def hex2lab(h):
    import cv2
    c = cv2.cvtColor(np.uint8(hex2rgb(h)[::-1]).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return np.array([c[0] * 100 / 255, c[1] - 128, c[2] - 128])


def match_palette(cents_lab, pp, neutral_penalty=15.0):
    """One-to-one: each colour cluster (Lab, L 0-100) -> the closest filament colour by CIEDE2000.
    Returns the list of chosen hex colours (per cluster) and their Lab values."""
    from scipy.optimize import linear_sum_assignment
    from skimage.color import deltaE_ciede2000
    pl = np.array([hex2lab(h) for h in pp])
    cl = np.asarray(cents_lab, float)
    cost = deltaE_ciede2000(cl[:, None], pl[None])
    # a clearly coloured cluster (tan boats) should not print as a neutral filament (gray): penalty
    chroma_c, chroma_p = np.hypot(cl[:, 1], cl[:, 2]), np.hypot(pl[:, 1], pl[:, 2])
    cost = cost + neutral_penalty * ((chroma_c[:, None] > 15) & (cl[:, None, 0] < 80) & (chroma_p[None] < 8))
    ri, ci = linear_sum_assignment(cost)
    mp = dict(zip(ri, ci))
    return [rgb2hex(hex2rgb(pp[mp[c]])) for c in range(len(cents_lab))], np.array([pl[mp[c]] for c in range(len(cents_lab))])
