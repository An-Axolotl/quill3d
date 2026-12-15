"""Exact parametric cherry blossoms fitted to the photo.

flower_outline(cx, cy, R, rot) -> (N,2) outline: 5 rounded petals, each with a notch at its tip.
petal_polys(cx, cy, R, rot)    -> 5 petal polygons (split at the valleys between petals).
fit_flowers(img_bgr, centers)   -> accepted flowers [(cx, cy, R, rot, score)] in pixel coords (x right, y down).
"""
import math
import numpy as np
import cv2

DEPTH = 0.42    # valley depth between petals (fraction of R)
NOTCH = 0.10    # notch depth at the petal tip
NOTCH_W = 0.10  # notch half-width (radians of local petal angle)


def radius(th, R, rot):
    """Polar radius of the blossom outline at angle th."""
    ph = (th - rot) * 5 / 2.0           # 0 at a petal tip
    lobe = np.abs(np.cos(ph)) ** 0.55    # rounded lobes, sharp-ish valleys
    local = np.angle(np.exp(1j * (th - rot) * 5)) / 5  # angle from the nearest tip, in [-pi/5, pi/5]
    notch = NOTCH * np.exp(-(local / NOTCH_W) ** 2)
    return R * ((1 - DEPTH) + DEPTH * lobe - notch)


def flower_outline(cx, cy, R, rot, n=200):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = radius(th, R, rot)
    return np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1)


def petal_polys(cx, cy, R, rot, n=60, inner=0.0):
    """Petal i spans the angles between two valleys, from radius `inner` out to the outline."""
    out = []
    for i in range(5):
        a0 = rot + (2 * i - 1) * math.pi / 5
        a1 = rot + (2 * i + 1) * math.pi / 5
        th = np.linspace(a0, a1, n)
        r = radius(th, R, rot)
        pts = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1)
        if inner > 0:
            th2 = np.linspace(a1, a0, 12)
            pts = np.vstack([pts, np.stack([cx + inner * np.cos(th2), cy + inner * np.sin(th2)], 1)])
        else:
            pts = np.vstack([pts, [[cx, cy]]])
        out.append(pts)
    return out


def blossom_map(img_bgr):
    """0..1 'is blossom' per pixel: pink (not lavender) or very light pinkish petals."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0] / 255.0, lab[..., 1] - 128, lab[..., 2] - 128
    pink = np.clip((A - 4) / 18.0, 0, 1) * (B > -0.45 * A)
    pale = np.clip((L - 0.78) / 0.12, 0, 1) * (A > 2)
    return np.clip(np.maximum(pink, 0.7 * pale), 0, 1).astype(np.float32)


def fit_flowers(img_bgr, centers, rot_steps=8, scales=(0.9, 1.15, 1.45, 1.8, 2.2), shifts=(-3, 0, 3),
                min_score=0.35, max_overlap=0.35, size_bonus=0.06):
    """centers: [(row, col, r_px)] (from LoG). Returns accepted [(cx, cy, R, rot, score)], best first."""
    Bm = blossom_map(img_bgr)
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gm = gm / (np.percentile(gm, 99) + 1e-6)
    H, W = Bm.shape
    cand = []
    for (y, x, r0) in centers:
        best = None
        for s in scales:
            R = r0 * s
            if R < 2.5:
                continue
            pad = int(R + 4)
            for dy in shifts:
                for dx in shifts:
                    cx, cy = x + dx, y + dy
                    x0, y0 = int(cx) - pad, int(cy) - pad
                    if x0 < 0 or y0 < 0 or x0 + 2 * pad >= W or y0 + 2 * pad >= H:
                        continue
                    bw, gw = Bm[y0:y0 + 2 * pad, x0:x0 + 2 * pad], gm[y0:y0 + 2 * pad, x0:x0 + 2 * pad]
                    for k in range(rot_steps):
                        rot = (2 * math.pi / 5) * k / rot_steps
                        o = flower_outline(cx - x0, cy - y0, R, rot, 90)
                        m = np.zeros(bw.shape, np.uint8)
                        cv2.fillPoly(m, [np.round(o).astype(np.int32)], 1)
                        ins = m > 0
                        if ins.sum() < 6:
                            continue
                        ring = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~ins
                        inside = bw[ins].mean()
                        outside = bw[ring].mean() if ring.any() else 0
                        edge = gw[np.clip(np.round(o[:, 1]).astype(int), 0, bw.shape[0] - 1),
                                  np.clip(np.round(o[:, 0]).astype(int), 0, bw.shape[1] - 1)].mean()
                        # valleys must be less blossom-like than petals: shape, not just a disc
                        score = 0.55 * inside - 0.2 * outside + 0.45 * min(1.0, edge) + size_bonus * math.log(s)
                        if best is None or score > best[4]:
                            best = (cx, cy, R, rot, score)
        if best is not None and best[4] >= min_score:
            cand.append(best)
    # greedy: best fits first, drop flowers that mostly overlap an accepted one
    cand.sort(key=lambda f: -f[4])
    acc, occ = [], np.zeros((H, W), np.uint8)
    for f in cand:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(flower_outline(*f[:4], 90)).astype(np.int32)], 1)
        a = m.sum()
        if a == 0 or (m & occ).sum() / a > max_overlap:
            continue
        acc.append(f)
        occ |= m
    return acc


def cover_part(mask, edge=None, max_flowers=6, coverage=0.85, rot_steps=10, spill=0.6):
    """Fit one or more stacked 5-petal flowers to one blossom shape (mask, px).
    Greedy: each new flower covers as much of the still-uncovered shape as possible, penalising spill
    outside the shape; later flowers are stacked in front. Returns [(cx, cy, R, rot)] back -> front."""
    m = mask.astype(np.uint8)
    if m.sum() < 8:
        return []
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = int(0.6 * max(y1 - y0, x1 - x0)) + 4
    M = np.pad(m[y0:y1, x0:x1], pad)
    Ed = None if edge is None else np.pad(edge[y0:y1, x0:x1], pad)
    rem = M.copy()
    total = M.sum()
    out = []
    for _ in range(max_flowers):
        if rem.sum() < (1 - coverage) * total or rem.sum() < 8:
            break
        dt = cv2.distanceTransform(rem, cv2.DIST_L2, 3)
        cands = []
        flat = np.argsort(dt.ravel())[::-1][:40]
        for idx in flat[::8]:
            cy, cx = np.unravel_index(idx, dt.shape)
            d = dt[cy, cx]
            if d < 1.5:
                continue
            for s in (1.0, 1.3, 1.6, 2.0):
                cands.append((cx, cy, d * s))
        best, bs = None, 0.0
        for cx, cy, R in cands:
            for k in range(rot_steps):
                rot = (2 * math.pi / 5) * k / rot_steps
                o = np.round(flower_outline(cx, cy, R, rot, 90)).astype(np.int32)
                F = np.zeros_like(M)
                cv2.fillPoly(F, [o], 1)
                gain = (F & rem).sum() - spill * (F & (1 - M)).sum()
                if Ed is not None:
                    gain += 0.5 * R * Ed[np.clip(o[:, 1], 0, M.shape[0] - 1), np.clip(o[:, 0], 0, M.shape[1] - 1)].mean() * 5
                if gain > bs:
                    best, bs = (cx, cy, R, rot), gain
        if best is None or bs < 0.15 * math.pi * best[2] ** 2 * 0.5:
            break
        F = np.zeros_like(M)
        cv2.fillPoly(F, [np.round(flower_outline(*best, 90)).astype(np.int32)], 1)
        rem = rem & (1 - F)
        out.append((best[0] - pad + x0, best[1] - pad + y0, best[2], best[3]))
    return out
