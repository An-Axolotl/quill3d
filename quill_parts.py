#!/usr/bin/env python3
"""Layered quilling from shape-preserving photo parts (SAM), <= 4 filaments, Bambu 3MF / gcode.

  1. SAM splits the photo into parts (each blossom, branch, hill, the river ...); leftovers -> superpixels.
  2. k-means palette (n colours); each part takes its majority colour, so colours mix as in the photo.
  3. Colours are stacked as depth layers (back = big-area colours like river/sky, front = small parts like
     blossoms). Each layer is a solid floor a bit higher than the one behind; a back layer continues
     underneath the front layers next to it (trunk under the blossoms), so front quills sit on top of it.
  4. Every part keeps its own shape: an outline strip along its edge, then a spiral coil that follows the
     outline (small parts) or flow strips (large parts; each strip coloured by the photo under it).

python quill_parts.py photo.jpg out/ --width 150 --colors 4
(run with .venv/bin/python for SAM; falls back to superpixels without it)
"""
import argparse, json, math, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, LineString, MultiPolygon
from shapely.ops import unary_union
from shapely import affinity

import quill as Q
from parts import parts_labelmap


# ---------------------------------------------------------------- palette
def to_lab(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255.0
    lab[..., 1:] -= 128
    return lab


def palette_kmeans(lab, n, palette=None, seed=0):
    from sklearn.cluster import KMeans
    if palette:
        cents = []
        for p in palette:
            c = cv2.cvtColor(Q.hex2rgb(p)[::-1].reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
            cents.append([c[0] * 100 / 255, c[1] - 128, c[2] - 128])
        return np.array(cents)
    X = lab.reshape(-1, 3)
    X = X[np.random.default_rng(seed).choice(len(X), min(len(X), 80000), replace=False)]
    w = np.array([0.7, 1.0, 1.0])
    return KMeans(n, n_init=8, random_state=seed).fit(X * w).cluster_centers_ / w


def lab2hex(c):
    c8 = np.array([c[0] * 255 / 100, c[1] + 128, c[2] + 128])
    rgb = cv2.cvtColor(np.clip(c8, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    return Q.rgb2hex(rgb)


# ---------------------------------------------------------------- raster -> polygons (mm)
def mask_polys(mask, px, H):
    """Binary mask (px) -> shapely (multi)polygon in mm, y up. 2x upsample keeps neighbours' edges within 0.25 px."""
    m2 = cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cnts, hier = cv2.findContours(m2, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return Polygon()
    hier = hier[0]
    polys = []

    def tomm(c):
        c = c[:, 0, :].astype(float) / 2.0 + 0.25
        return np.stack([c[:, 0] * px, (H - c[:, 1]) * px], 1)

    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        holes = []
        j = hier[i][2]
        while j != -1:
            if len(cnts[j]) >= 3:
                holes.append(tomm(cnts[j]))
            j = hier[j][0]
        p = Polygon(tomm(c), holes).buffer(0)
        if not p.is_empty:
            polys.append(p)
    return unary_union(polys).buffer(0.06).buffer(-0.06).simplify(0.04) if polys else Polygon()


# ---------------------------------------------------------------- shaped coil
def ring_pts(poly, step=0.3):
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda p: p.area)
    from shapely.geometry.polygon import orient
    ext = np.asarray(orient(poly, 1.0).exterior.coords)[:-1]
    return Q.resample(np.vstack([ext, ext[:1]]), step)[:-1]


def shaped_spiral(poly, pitch, min_area=0.5):
    """Spiral that follows the part's own outline inward (concentric offsets, blended turn to turn)."""
    rings = []
    k = 1
    while True:
        r = poly.buffer(-pitch * k, join_style="round")
        if r.is_empty or r.area < min_area:
            break
        if isinstance(r, MultiPolygon):  # stop when the shape splits; keep the biggest lobe
            r = max(r.geoms, key=lambda p: p.area)
        rings.append(r)
        k += 1
        if k > 40:
            break
    if not rings:
        return None
    pts = []
    N = 160
    R = [ring_pts(r) for r in rings]
    R = [np.stack([np.interp(np.linspace(0, len(x), N, endpoint=False), np.arange(len(x) + 1),
                             np.append(x[:, i], x[0, i])) for i in range(2)], 1) for x in R]
    # align starts: rotate each ring so its start is nearest the previous ring's start
    for i in range(1, len(R)):
        j = np.argmin(np.linalg.norm(R[i] - R[i - 1][0], axis=1))
        R[i] = np.roll(R[i], -j, axis=0)
    t = np.linspace(0, 1, N, endpoint=False)[:, None]
    for i in range(len(R) - 1):
        pts.append((1 - t) * R[i] + t * R[i + 1])
    last = R[-1]
    c = np.asarray(rings[-1].centroid.coords)[0]
    pts.append((1 - 0.6 * t) * last + 0.6 * t * c)  # final turn curls into the centre
    return np.vstack(pts)


def spiral_from_rings(rings, N=None, curl=True):
    """One strip through nested rings (outer -> inner): each turn blends into the next smaller ring,
    the last turn curls into the centre."""
    R = [ring_pts(r, step=0.2) for r in rings]
    if N is None:
        N = int(np.clip(len(R[0]), 24, 400))
    R = [np.stack([np.interp(np.linspace(0, len(x), N, endpoint=False), np.arange(len(x) + 1),
                             np.append(x[:, i], x[0, i])) for i in range(2)], 1) for x in R]
    for i in range(1, len(R)):
        j = np.argmin(np.linalg.norm(R[i] - R[i - 1][0], axis=1))
        R[i] = np.roll(R[i], -j, axis=0)
    t = np.linspace(0, 1, N, endpoint=False)[:, None]
    pts = [(1 - t) * R[i] + t * R[i + 1] for i in range(len(R) - 1)]
    if curl:
        c = np.asarray(rings[-1].centroid.coords)[0]
        pts.append((1 - 0.6 * t) * R[-1] + 0.6 * t * c)
    else:   # shape split into lobes below: end on the last full ring
        pts.append(np.vstack([R[-1], R[-1][:1]]))
    return np.vstack(pts)


def spiral_all(poly, pitch, min_area=0.05, out=None, depth=0):
    """Swirl to the centre: the shape's own inward offsets (a triangle -> smaller triangles) joined into one
    spiral strip; where the shape pinches into lobes, each lobe gets its own swirl."""
    if out is None:
        out = []
    if isinstance(poly, MultiPolygon):
        for g in poly.geoms:
            spiral_all(g, pitch, min_area, out, depth)
        return out
    if poly.is_empty or poly.area < min_area:
        return out
    rings = [poly]
    k = 1
    split = False
    while k < 60:
        r = poly.buffer(-pitch * k, join_style="mitre", mitre_limit=3.0)
        if r.is_empty or r.area < min_area:
            break
        if isinstance(r, MultiPolygon):
            lobes = [g for g in r.geoms if g.area >= min_area]
            if len(lobes) > 1 and depth < 6:
                for g in lobes:
                    spiral_all(g, pitch, min_area, out, depth + 1)
                split = True
                break
            r = max(r.geoms, key=lambda q: q.area)
        rings.append(r)
        k += 1
    out.append(spiral_from_rings(rings, curl=not split))
    return out


def self_overlap(P, w):
    """Share of a strip's own footprint lost to self-overlap (0 = clean)."""
    from shapely.geometry import LineString as _LS
    ls = _LS(P)
    if ls.length < 1e-6:
        return 0.0
    return max(0.0, 1.0 - ls.buffer(w / 2, quad_segs=3).area / (ls.length * w + math.pi * w * w / 4))


def turn_pinch(P, w, gap):
    """Area (mm^2) where a strip's own turns come closer than gap: the slicer fuses them there and breaks the
    strip into short beads with zig-zag gap fill."""
    from shapely.geometry import LineString as _LS
    if P is None or len(P) < 3:
        return 0.0
    g = _LS(P).buffer(w / 2, quad_segs=4)
    return g.buffer(gap / 2, quad_segs=4).buffer(-gap / 2, quad_segs=4).difference(g).area


def trim_pinch(P, w, gap, keep=0.35):
    """Longest start of strip P (outer turns first) whose turns stay apart; None if less than keep of it."""
    if P is None or len(P) < 6:
        return None
    if turn_pinch(P, w, gap) <= 0.02:
        return P
    lo, hi = 5, len(P) - 1
    while hi - lo > 3:
        mid = (lo + hi) // 2
        if turn_pinch(P[:mid], w, gap) <= 0.02:
            lo = mid
        else:
            hi = mid
    return P[:lo] if lo >= keep * len(P) else None


SWIRL_STATS = []
DSTAT = {}


def _radial(poly, c, M):
    """Distance from c to the outline of poly along M rays (nearest hit)."""
    from shapely.geometry import LineString as _LS
    ext = poly.exterior
    big = 4 * math.sqrt(poly.area) + 10
    th = np.linspace(0, 2 * np.pi, M, endpoint=False)
    R = np.full(M, np.nan)
    for i, t in enumerate(th):
        hit = _LS([c, c + big * np.array([math.cos(t), math.sin(t)])]).intersection(ext)
        if hit.is_empty:
            continue
        pts = [hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
        if pts:
            R[i] = min(math.hypot(p.x - c[0], p.y - c[1]) for p in pts)
    return th, R


def polar_swirl(poly, pitch, alpha=0.75, core=0.3, M=256, smooth_deg=10.0, inner_deg=30.0,
                shift=0.0, loose=1.0, hole=False, tip_ratio=3.5, fill_core=True):
    """Smooth swirl to the centre of a cell, like a paper coil: the cell's outline as a radius function
    R(theta) about the coil core, smoothed; one continuous strip winds inward, every turn a smaller copy of
    the cell.
      shift: 0 = core at the cell's deepest point (round / eye coil); >0 = core moved toward the cell's
             round end and the turns fan out toward its point (teardrop / marquise pinch)
      loose: >1 = outer turns looser than the core (a released paper coil: tight core, open outside)
      hole:  end at the core radius with no curl (the hole the quilling tool leaves)"""
    from shapely.ops import polylabel
    from shapely.geometry import Point as _Pt
    from scipy.ndimage import gaussian_filter1d
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda q: q.area)
    if poly.is_empty or poly.area < 0.3:
        return None
    c = np.asarray(polylabel(poly, tolerance=0.05).coords)[0]
    th, R = _radial(poly, c, M)
    if np.isnan(R).all():
        return None
    if shift > 0:
        # core toward the round end = away from the farthest point (the coil's tip)
        Rs = gaussian_filter1d(np.where(np.isnan(R), np.nanmin(R), R), M / 24, mode="wrap")
        tip = th[int(np.argmax(Rs))]
        u = -np.array([math.cos(tip), math.sin(tip)])
        room = poly.buffer(-(core + 1.2 * pitch))
        d = shift * (np.nanmax(R) - np.nanmin(R)) * 0.5
        for _ in range(8):
            c2 = c + u * d
            if not room.is_empty and room.contains(_Pt(c2)):
                th2, R2 = _radial(poly, c2, M)
                if not np.isnan(R2).all() and np.nanmax(R2) / max(np.nanmin(R2), 1e-6) <= tip_ratio:
                    c, th, R = c2, th2, R2
                    alpha = 1.0      # scale about the core: turns fan out toward the tip
                    break
            d *= 0.7
    R = np.where(np.isnan(R), np.nanmin(R), R)
    # outer turn: rounded corners (smoothing only trims protrusions, never pushes into the wall);
    # inner turns: blend towards a much rounder version, so the swirl ends in soft round curls
    sd = smooth_deg / 360 * M
    R_out = np.minimum(gaussian_filter1d(R, sd, mode="wrap"), R) if sd > 0 else R
    R_out = gaussian_filter1d(R_out, max(1.0, sd / 3), mode="wrap")
    R_out = np.minimum(R_out, R)
    R_in = gaussian_filter1d(R_out, inner_deg / 360 * M, mode="wrap")
    R = R_out
    Rmin = R.min()
    if Rmin < core + 0.1:
        return None
    dr = np.minimum(pitch * (R / Rmin) ** alpha, (1e9 if alpha >= 1 else 1.8) * pitch)   # teardrop: pure scaling
    # step per turn: loose outside -> 1 x pitch at the core;  h(u) = cumulative steps after u turns
    turns = max(0.6, (Rmin - core) / (pitch * (1 + (loose - 1) / 2)))
    polar_swirl.last_turns = float(turns)
    per = max(64, int(np.sum(np.hypot(np.diff(np.append(R, R[0])), R * 2 * np.pi / M)) / 0.2))   # ~0.2 mm steps
    phi = np.linspace(0, 2 * np.pi * turns, int(per * turns) + 2)
    tt = np.mod(phi, 2 * np.pi)
    uu = phi / (2 * np.pi)
    hh = uu + (loose - 1) * (uu - uu ** 2 / (2 * turns))
    Ro_ = np.interp(tt, np.append(th, 2 * np.pi), np.append(R, R[0]))
    Rr_ = np.interp(tt, np.append(th, 2 * np.pi), np.append(R_in, R_in[0]))
    f_ = np.clip(uu / turns, 0, 1) ** 0.8
    Ri = (1 - f_) * Ro_ + f_ * np.minimum(Rr_, Ro_ + 0.5 * pitch)
    di = np.interp(tt, np.append(th, 2 * np.pi), np.append(dr, dr[0]))
    r = np.maximum(Ri - di * hh, core)
    P = np.c_[c[0] + r * np.cos(tt), c[1] + r * np.sin(tt)]
    if fill_core and turns >= 1:
        # leftover eye along the long axis (narrow side hit the core first): run the strip on into a centre line
        from shapely.geometry import LineString as _LS2
        n1 = max(8, int(per))
        last = P[-n1:]
        try:
            hole_ = Polygon(last).buffer(0).buffer(-pitch, join_style="round")
        except Exception:
            hole_ = Polygon()
        if not hole_.is_empty and hole_.area > 0.2:
            hp = max(hole_.geoms, key=lambda q: q.area) if isinstance(hole_, MultiPolygon) else hole_
            xy = np.asarray(hp.minimum_rotated_rectangle.exterior.coords)[:4]
            e1, e2 = np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])
            ax = (xy[1] - xy[0]) if e1 >= e2 else (xy[2] - xy[1]); ax = ax / (np.linalg.norm(ax) + 1e-9)
            cc = np.asarray(hp.centroid.coords)[0]
            vein = _LS2([cc - ax * 50, cc + ax * 50]).intersection(hp.buffer(pitch * 0.5))
            if vein.geom_type == "MultiLineString":
                vein = max(vein.geoms, key=lambda g: g.length)
            if not vein.is_empty and vein.geom_type == "LineString" and vein.length >= 0.8:
                V = np.asarray(vein.coords)
                if np.linalg.norm(V[0] - P[-1]) > np.linalg.norm(V[-1] - P[-1]):
                    V = V[::-1]
                return Q.resample(np.vstack([P, V]), 0.2)
    if not hole:
        # end: curl the last quarter turn into the centre
        q = np.linspace(0, 1, max(4, per // 4))[:, None]
        t_end = tt[-1] + q[:, 0] * np.pi / 2
        r_end = r[-1] * (1 - q[:, 0])
        P = np.vstack([P, np.c_[c[0] + r_end * np.cos(t_end), c[1] + r_end * np.sin(t_end)]])
    return Q.resample(P, 0.2)


# ---------------------------------------------------------------- main build
def build(a):
    img0 = cv2.imread(a.image)
    if img0 is None:
        sys.exit(f"cannot read {a.image}")
    h0, w0 = img0.shape[:2]
    Wp = int(round(a.width / a.px)); Hp = int(round(h0 * Wp / w0))
    img = cv2.resize(img0, (Wp, Hp), interpolation=cv2.INTER_AREA)
    H = Hp
    lab = to_lab(cv2.bilateralFilter(img, 5, 30, 3))

    # 1. parts (on the original image: SAM sees it at full detail)
    kw = dict(crop_downscale=a.sam_crop_down, iou=a.sam_iou, stab=a.sam_stab) if a.segmenter in ("sam", "sam2") else {}
    tag = f"{a.segmenter}_p{a.sam_points}_c{a.sam_crops}d{a.sam_crop_down}_i{a.sam_iou}_s{a.sam_stab}_b{int(a.blossoms == 1)}"
    os.makedirs(a.cache_dir or a.out, exist_ok=True)
    VFL = []
    LAY = None
    OWN = None
    THING_IDS = np.zeros(0, int)
    if a.segmenter == "npz":
        # decomposition from layers3d.py: visible owner + depth layer per pixel
        z_ = np.load(a.parts_npz)
        P0, BL0 = z_["P"], {}
        LAY = cv2.resize(z_["LAY"].astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        OWN = cv2.resize(z_["OWN"].astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(np.int32) if "OWN" in z_ else None
        THING_IDS = np.nonzero(z_["kinds"] == "thing")[0] if "kinds" in z_ else np.zeros(0, int)
        THING_LABELS = z_["labels"] if "labels" in z_ else None
        if a.smooth_px > 0:   # staircase edges from the low-res photo -> smooth (median = majority at 2-label edges)
            k_ = 2 * a.smooth_px + 1
            P0 = cv2.resize(P0.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(np.uint16)
            for _ in range(2):
                P0 = cv2.medianBlur(P0, min(5, k_))
            P0 = P0.astype(np.int32)
            LAY = cv2.medianBlur(LAY.astype(np.uint8), min(5, k_)).astype(np.int32)
            if OWN is not None:
                OWN = cv2.medianBlur(OWN.astype(np.uint16), min(5, k_)).astype(np.int32)
        print("layers from", a.parts_npz, "K =", LAY.max() + 1)
    elif a.segmenter == "vit":
        # QuillViT: parts + exact parametric flowers straight from the network
        from vitseg import vit_segment
        P0, VFL = vit_segment(img0, a.vit_ckpt, a.vit_scale,
                              cache=os.path.join(a.cache_dir or a.out, f"vit_{os.path.basename(a.image)}_s{a.vit_scale}.npz"),
                              out_png=os.path.join(a.out, "vit_seg.png"))
        BL0 = {}
        print("ViT flowers:", len(VFL))
    else:
        P0, BL0 = parts_labelmap(img0, use_sam=not a.no_sam, points_per_side=a.sam_points, crop_layers=a.sam_crops,
                                 segmenter="fz" if a.no_sam else a.segmenter, blossoms=(a.blossoms == 1),
                                 cache=os.path.join(a.cache_dir or a.out, f"parts_{tag}.npz"), **kw)
    P = cv2.resize(P0.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    uq, P = np.unique(P, return_inverse=True); P = P.reshape(Hp, Wp)
    nP = P.max() + 1
    sc = Wp / w0
    BL = {}
    for k_, (yy_, xx_, rr_) in BL0.items():
        j = np.searchsorted(uq, k_)
        if j < len(uq) and uq[j] == k_:
            BL[int(j)] = (xx_ * sc * a.px, (H - 1 - yy_ * sc) * a.px, rr_ * sc * a.px)  # centre mm (x, y up), radius mm
    print("blossom parts (prompted):", len(BL))
    print("parts:", nP)

    # 2. palette + part colours (majority vote)
    palette = [p.strip() for p in a.palette.split(",") if p.strip()] or None
    n = len(palette) if palette else a.colors
    area_px = np.bincount(P.ravel(), minlength=nP).astype(float)
    mean_lab = np.stack([np.bincount(P.ravel(), weights=lab[..., i].ravel(), minlength=nP) for i in range(3)], 1) / np.maximum(area_px, 1)[:, None]
    if a.dark_black and (n < 2 or not (mean_lab[:, 0] <= a.black_L).any()):
        a.dark_black = 0  # no black filament: single colour, or nothing dark in the image
        print("dark_black off (n=%d)" % n)
    if a.dark_black:
        # the darkest colour prints as black only if the dark areas are near-neutral (ink, shadow); a saturated
        # dark colour (navy waves) keeps its own hue and is matched to a filament like the others
        dk_ = mean_lab[:, 0] <= a.black_L
        chroma_ = float(np.average(np.hypot(mean_lab[dk_, 1], mean_lab[dk_, 2]), weights=area_px[dk_] + 1e-9))
        if chroma_ > a.black_chroma:
            a.dark_black = 0
            print(f"dark_black off: dark areas are coloured (chroma {chroma_:.0f} > {a.black_chroma})")
    if a.color_mode == "shape" and not palette:
        # shapes first, colours second: palette = area-weighted k-means over the shapes' mean colours
        from sklearn.cluster import KMeans
        w = np.array([0.7, 1.0, 1.0])
        if a.dark_black:
            # black is a fixed filament (branches, dividers); cluster the other n-1 from the non-dark shapes
            light = mean_lab[:, 0] > a.black_L
            km = KMeans(n - 1, n_init=10, random_state=a.seed).fit(mean_lab[light] * w, sample_weight=area_px[light])
            cents = np.vstack([km.cluster_centers_ / w, [[8.0, 0.0, 0.0]]])
        else:
            km = KMeans(n, n_init=10, random_state=a.seed).fit(mean_lab * w, sample_weight=area_px)
            cents = km.cluster_centers_ / w
    else:
        cents = palette_kmeans(lab, n, palette, a.seed)
    dark = int(np.argmin(cents[:, 0]))
    cents_assign = cents.copy()
    if a.dark_black:
        cents = cents.copy(); cents[dark] = [8.0, 0.0, 0.0]  # print the darkest filament as black
    d = np.linalg.norm(lab.reshape(-1, 1, 3) - cents_assign[None], axis=2)
    pix = d.argmin(1).reshape(Hp, Wp)
    if a.color_mode == "shape":
        pc = np.linalg.norm(mean_lab[:, None] - cents_assign[None], axis=2).argmin(1)
    else:
        cnt = np.zeros((nP, n), int)
        np.add.at(cnt, (P.ravel(), pix.ravel()), 1)
        pc = cnt.argmax(1)
    if OWN is not None:
        # layers3d objects carry one colour each (the boot is brown, its shaded side too); a sub-part keeps its
        # own colour only if it differs from its object by more than shading (lightness counts half)
        no_ = int(OWN.max()) + 1
        oa_ = np.bincount(OWN.ravel(), minlength=no_).astype(float)
        om_ = np.stack([np.bincount(OWN.ravel(), weights=lab[..., i].ravel(), minlength=no_) for i in range(3)], 1) / np.maximum(oa_, 1)[:, None]
        oc_ = np.linalg.norm(om_[:, None] - cents_assign[None], axis=2).argmin(1)
        po_ = np.zeros((nP, no_), np.int64)
        np.add.at(po_, (P.ravel(), OWN.ravel()), 1)
        po_ = po_.argmax(1)
        dw_ = np.linalg.norm((mean_lab - om_[po_]) * [0.5, 1, 1], axis=1)
        same_ = dw_ < a.npz_color_own   # npz_color_own 0: every part keeps its own colour
        print(f"object colours: {int(same_.sum())}/{nP} parts take their object's colour, {int((~same_).sum())} keep their own")
        pc = np.where(same_, oc_[po_], pc)
        TC_ = dict(kv.split("=", 1) for kv in a.thing_colors.split(",") if "=" in kv)
        TC_ = {k.strip(): v.strip() for k, v in TC_.items()}
        if len(THING_IDS) and a.print_palette:
            # prompted things (gravel, a boat, a mountain) print as ONE colour: the filament closest to their mean
            from skimage.color import deltaE_ciede2000 as _de
            _, plab_ = Q.match_palette(cents, Q.palette_spec(a.print_palette))
            for t_ in THING_IDS:
                if t_ < no_ and oa_[t_] > 0:
                    d_ = _de(np.repeat(om_[t_][None], n, 0), plab_)
                    # a near-neutral thing (white gravel) does not print in a strongly coloured filament
                    if np.hypot(*om_[t_][1:]) < 8:
                        d_ = d_ + 15.0 * (np.hypot(plab_[:, 1], plab_[:, 2]) > 15)
                    elif np.hypot(*om_[t_][1:]) > 15 and om_[t_][0] < 80:   # coloured thing (sand) not in white/gray
                        d_ = d_ + 15.0 * (np.hypot(plab_[:, 1], plab_[:, 2]) < 8)
                    ct_ = int(np.argmin(d_))
                    lbl_ = str(THING_LABELS[t_])
                    if lbl_ in TC_:   # user override: --thing-colors "sand=brown"
                        hx_ = Q.hex2lab(Q.palette_spec(TC_[lbl_])[0])
                        ct_ = int(np.argmin(np.linalg.norm(plab_ - hx_, axis=1)))
                    pc[po_ == t_] = ct_
    if a.dark_black and a.black_max_mm > 0:
        # black only for thin parts (branches, twigs); big dark areas (shadowed hills) take the nearest other colour
        bnd = np.zeros(P.shape, bool)
        bnd[:-1] |= P[:-1] != P[1:]; bnd[1:] |= P[:-1] != P[1:]
        bnd[:, :-1] |= P[:, :-1] != P[:, 1:]; bnd[:, 1:] |= P[:, :-1] != P[:, 1:]
        dtb = cv2.distanceTransform((~bnd).astype(np.uint8), cv2.DIST_L2, 3)
        thick = np.zeros(nP); np.maximum.at(thick, P.ravel(), dtb.ravel())
        dd = np.linalg.norm(mean_lab[:, None] - cents_assign[None], axis=2); dd[:, dark] = 1e9
        nb = 0
        for p_ in np.nonzero((pc == dark) & (2 * thick * a.px > a.black_max_mm))[0]:
            pc[p_] = dd[p_].argmin(); nb += 1
        print("big dark parts moved off black:", nb)
    C = pc[P]
    P0_outline_ = P.copy()
    if a.color_refine_mm2 > 0:
        # a part can hold several colours (the layer split merged a light sole into a brown boot): pixel-level
        # nearest colour, cleaned; areas that disagree with their part and are big enough take their own colour
        from skimage.morphology import remove_small_objects as _rso2
        dpx_ = np.linalg.norm(lab.reshape(-1, 1, 3) - cents_assign[None], axis=2).argmin(1).reshape(C.shape)
        sg_ = max(0.5, a.part_outline_smooth_mm / a.px)
        dpx_ = np.stack([cv2.GaussianBlur((dpx_ == c_).astype(np.float32), (0, 0), sg_) for c_ in range(n)]).argmax(0)
        chg_ = np.zeros(C.shape, bool)
        for c_ in range(n):
            chg_ |= _rso2((dpx_ == c_) & (C != c_), max(1, int(a.color_refine_mm2 / a.px ** 2)))
        C = np.where(chg_, dpx_, C).astype(C.dtype)
        print(f"colour refine: {chg_.mean():.1%} of picture recoloured inside parts (areas >= {a.color_refine_mm2} mm^2)")
    # main object(s) vs background: background = the depth layer that owns the picture border (else the
    # border colour's region); the object gets the dense fill, the background keeps its own style
    OBJ = None
    if a.dense or a.obj_outline or a.background == "solid":
        if LAY is not None and LAY.max() > 0:
            Lb = np.concatenate([LAY[0], LAY[-1], LAY[:, 0], LAY[:, -1]])
            bgl = int(np.bincount(Lb).argmax())
            OBJ = LAY != bgl
            if a.obj_bg_color_only:
                # the border layer is background only where it has the border's colour (sky); other big colour
                # areas in it (the sea under a wave) belong to the picture's subject
                Cb_ = np.concatenate([C[0], C[-1], C[:, 0], C[:, -1]])[Lb == bgl]
                bc_ = int(np.bincount(Cb_[Cb_ >= 0]).argmax())
                from skimage.morphology import remove_small_objects as _rsb
                ex_ = _rsb((LAY == bgl) & (C != bc_), max(1, int(a.obj_bg_min_mm2 / a.px ** 2)))
                if ex_.any():
                    print(f"main object: + {ex_.mean():.1%} of the picture from the border layer (not its colour)")
                OBJ = OBJ | ex_
        else:
            Cb = np.concatenate([C[0], C[-1], C[:, 0], C[:, -1]])
            bc = int(np.bincount(Cb[Cb >= 0]).argmax())
            from skimage.measure import label as _label
            lb_ = _label(C == bc, connectivity=1)
            bl_ = np.unique(np.concatenate([lb_[0], lb_[-1], lb_[:, 0], lb_[:, -1]]))
            OBJ = ~np.isin(lb_, bl_[bl_ > 0])
        sig_ = a.smooth_mm / a.px
        OBJ = cv2.GaussianBlur(OBJ.astype(np.float32), (0, 0), max(0.5, sig_)) > 0.5
        from scipy.ndimage import binary_fill_holes
        OBJ = binary_fill_holes(OBJ)
        if OWN is not None and len(THING_IDS):
            OBJ = OBJ | np.isin(OWN, THING_IDS)   # prompted things are subject, even when white like the border
        if a.obj_min_mm2 > 0:   # crumbs of the object (a lone blossom tip) would print as outline-only dots
            from skimage.morphology import remove_small_objects as _rso_o
            OBJ = _rso_o(OBJ, max(1, int(a.obj_min_mm2 / a.px ** 2)))
        print(f"main object: {OBJ.mean():.1%} of the picture ")

    INK = None
    ink_on = a.ink == 1 or (a.ink == -1 and n >= 2 and a.dark_black)
    if ink_on or (a.obj_outline and OBJ is not None and n >= 2):
        # line art (ink on paper): the dark lines become ONE solid shape, cleaned and thickened;
        # the main object's edge gets a solid outline in the same (darkest) filament
        light_ = [c for c in range(n) if c != dark]
        paper = max(light_, key=lambda c: cents_assign[c, 0])
        if ink_on:
            INK, ink_w = ink_mask(lab, cents_assign[dark, 0], cents_assign[paper, 0], a)
            if a.ink == -1 and n >= 3 and ink_w[1] > a.ink_auto_max_mm:
                # auto: thick "strokes" at the bottom = shaded/photo image, not line art -> no ink layer
                print(f"ink auto: bottom stroke {ink_w[1]:.1f} mm > {a.ink_auto_max_mm} mm, not line art -> ink off")
                INK = np.zeros((Hp, Wp), bool)
            INK_line_ = INK.any()
        else:
            INK_line_ = False
            INK = np.zeros((Hp, Wp), bool)
        if OBJ is not None and a.island_mm2 > 0:
            # small colour islands inside the object (brown specks by the leaves, white glints on the boot) take
            # the colour around them: they print as unclear patches
            from skimage.morphology import remove_small_objects as _rsi
            from scipy.ndimage import distance_transform_edt as _edt
            small_ = np.zeros(C.shape, bool)
            lt_i_ = int(np.argmax(cents_assign[:, 0]))
            for c_ in range(n):
                m_ = (C == c_) & OBJ
                lim_ = a.island_light_mm2 if c_ == lt_i_ else a.island_mm2   # white inside the object reads as a hole
                small_ |= m_ & ~_rsi(m_, max(1, int(lim_ / a.px ** 2)), connectivity=1)
            if OWN is not None and len(THING_IDS):
                # a prompted thing keeps its own colour even when small (a little mountain); specks of OTHER colours
                # inside it (white glints in the blossoms) are still merged
                tc_ = np.full(int(OWN.max()) + 1, -1)
                for t_ in THING_IDS:
                    mt_ = OWN == t_
                    if mt_.any():
                        tc_[t_] = np.bincount(C[mt_], minlength=n).argmax()
                small_ &= ~((tc_[OWN] >= 0) & (C == tc_[OWN]))
            if small_.any():
                # fill from the nearest real colour area (not black: the outline would swallow pale stems)
                src_ = ~small_ & OBJ & (C != dark)
                _, (iy_, ix_) = _edt(~src_, return_indices=True)
                C = np.where(small_, C[iy_, ix_], C).astype(C.dtype)
            print(f"colour islands < {a.island_mm2} mm^2 merged: {small_.mean():.2%} of picture")
        if a.region_color and a.print_palette:
            # region touch-ups: --region-color "mask.png=colour:dark|light|all;..." (mask at the input image size):
            # inside the mask, the black pixels (dark), the non-black ones (light) or all take that filament colour
            _, plg_ = Q.match_palette(cents, Q.palette_spec(a.print_palette))
            for spec_ in a.region_color.split(";"):
                if "=" not in spec_:
                    continue
                mp_, rest_ = spec_.split("=", 1)
                col_, mode_ = (rest_.split(":", 1) + ["all"])[:2]
                Mr_ = cv2.imread(mp_.strip(), cv2.IMREAD_GRAYSCALE)
                Mr_ = cv2.resize(Mr_, (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 127
                tc_ = int(np.argmin(np.linalg.norm(plg_ - Q.hex2lab(Q.palette_spec(col_.strip())[0]), axis=1)))
                sel_ = Mr_ & ((C == dark) if mode_ == "dark" else (C != dark) if mode_ == "light" else True)
                C = np.where(sel_, tc_, C).astype(C.dtype)
                print(f"region colour: {sel_.sum() * a.px ** 2:.0f} mm^2 in {os.path.basename(mp_.strip())} ({mode_}) -> {col_.strip()}")
            if OBJ is not None and a.region_crumb_mm2 > 0:
                # recolouring leaves crumbs of the old colours (blossom bits on a recoloured trunk): merge them
                from skimage.morphology import remove_small_objects as _rsc
                from scipy.ndimage import distance_transform_edt as _edt2
                cr_ = np.zeros(C.shape, bool)
                for c_ in range(n):
                    m_ = (C == c_) & OBJ
                    cr_ |= m_ & ~_rsc(m_, max(1, int(a.region_crumb_mm2 / a.px ** 2)), connectivity=1)
                if cr_.any():
                    _, (iy2_, ix2_) = _edt2(cr_, return_indices=True)
                    C = np.where(cr_, C[iy2_, ix2_], C).astype(C.dtype)
        if a.recolor and a.print_palette:
            # hand touch-ups: --recolor "x,y,r=colour;..." (mm from the bottom-left corner): every non-black pixel in
            # the disc takes that filament colour
            _, plr_ = Q.match_palette(cents, Q.palette_spec(a.print_palette))
            yy_, xx_ = np.mgrid[0:Hp, 0:Wp]
            for spec_ in a.recolor.split(";"):
                if "=" not in spec_:
                    continue
                xyr_, col_ = spec_.split("=", 1)
                x_, y_, r_ = [float(v) for v in xyr_.split(",")]
                tc_ = int(np.argmin(np.linalg.norm(plr_ - Q.hex2lab(Q.palette_spec(col_.strip())[0]), axis=1)))
                disc_ = (xx_ * a.px - x_) ** 2 + ((Hp - 1 - yy_) * a.px - y_) ** 2 <= r_ ** 2
                ch_ = disc_ & (C != dark)
                C = np.where(ch_, tc_, C).astype(C.dtype)
                print(f"recolour: {ch_.sum() * a.px ** 2:.1f} mm^2 at ({x_}, {y_}) -> {col_.strip()}")
        if a.obj_outline and OBJ is not None:
            hw_ = a.obj_outline_mm / 2 / a.px
            d_in = cv2.distanceTransform(OBJ.astype(np.uint8), cv2.DIST_L2, 5)
            d_out = cv2.distanceTransform((~OBJ).astype(np.uint8), cv2.DIST_L2, 5)
            # mostly outside the edge (thin stems keep their colour), a little inside to seal it
            band_ = (OBJ & (d_in <= 2 * hw_ * a.obj_outline_in)) | (~OBJ & (d_out <= 2 * hw_ * (1 - a.obj_outline_in)))
            band_[:1] = band_[-1:] = False; band_[:, :1] = band_[:, -1:] = False
            INK = INK | band_
            r_ = max(1, int(round(a.ink_gap_mm / 2 / a.px)))
            INK = cv2.morphologyEx(INK.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)).astype(bool)
            from skimage.morphology import remove_small_holes as _rsh
            INK = _rsh(INK, max(1, int(a.ink_fill_mm2 / a.px ** 2)))
            print(f"object outline: {a.obj_outline_mm} mm solid edge")
        if OBJ is not None and not (ink_on and INK_line_):
            # no line-art ink (shaded picture): the object's black parts join the ink shape, so they get the
            # same dense black swirls (thick areas) or solid line (thin) as line art does
            INK = INK | ((C == dark) & OBJ)
        if OBJ is not None and (a.part_outline_mm > 0 or a.ink_detail_mm > 0):
            from skimage.morphology import remove_small_objects as _rso, skeletonize as _skel
            ell_ = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(round(d / 2 / a.px))) + 1,) * 2)
            if a.part_outline_mm > 0:
                # solid dark line where two different colour areas meet inside the object (cleaned colour map:
                # one-hot blur + argmax, tiny islands dropped, so texture specks draw no lines)
                sig_ = max(0.5, a.part_outline_smooth_mm / a.px)
                Cc = np.stack([cv2.GaussianBlur((C == c_).astype(np.float32), (0, 0), sig_) for c_ in range(n)]).argmax(0)
                big_ = np.zeros(Cc.shape, bool)
                for c_ in range(n):
                    big_ |= _rso((Cc == c_) & OBJ, max(1, int(a.part_outline_min_mm2 / a.px ** 2)))
                e_ = np.zeros(Cc.shape, bool)
                OWNc_ = OWNb_ = None
                Pc_ = Pb_ = None
                if a.part_outline_sub_mm2 > 0:
                    Pc_ = P0_outline_
                    Pb_ = np.zeros(P.shape, bool)
                    ar_ = np.bincount(Pc_[OBJ].ravel())
                    for p_ in np.nonzero(ar_ * a.px ** 2 >= a.part_outline_sub_mm2)[0]:
                        Pb_ |= (Pc_ == p_) & OBJ
                if OWN is not None and a.part_outline_objects:
                    OWNc_ = cv2.medianBlur(OWN.astype(np.uint16), 5).astype(np.int32) if OWN.max() < 65535 else OWN
                    OWNb_ = np.zeros(OWN.shape, bool)
                    for o_ in np.unique(OWNc_[OBJ]):
                        OWNb_ |= _rso((OWNc_ == o_) & OBJ, max(1, int(a.part_outline_min_mm2 / a.px ** 2)))
                for sl0, sl1 in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                                 ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
                    d_ = (Cc[sl0] != Cc[sl1]) & big_[sl0] & big_[sl1]
                    if OWNc_ is not None:   # separate layers3d objects (toe cap, tongue, sole) of one colour
                        d_ |= (OWNc_[sl0] != OWNc_[sl1]) & OWNb_[sl0] & OWNb_[sl1]
                    if Pb_ is not None:     # big sub-parts (toe cap, sole) split by SAM inside one object
                        d_ |= (Pc_[sl0] != Pc_[sl1]) & Pb_[sl0] & Pb_[sl1]
                    e_[sl0] |= d_
                d_e = cv2.distanceTransform((~e_).astype(np.uint8), cv2.DIST_L2, 5)
                PL = (d_e <= a.part_outline_mm / 2 / a.px) & OBJ
                PL = _rso(PL, max(1, int(a.part_outline_mm * a.part_outline_min_len_mm / a.px ** 2)))
                INK = INK | PL
                print(f"part outlines: {a.part_outline_mm} mm between colour areas, {PL.mean():.1%} of picture")
            if a.ink_detail_mm > 0:
                # thin dark details (laces, seams, creases): black-hat of lightness, darker than the surroundings
                # by > ink_detail_dL and narrower than ink_detail_mm, kept only as elongated strokes
                L_ = cv2.GaussianBlur(lab[..., 0], (0, 0), max(0.5, 0.15 / a.px))
                bh_ = cv2.morphologyEx(L_, cv2.MORPH_BLACKHAT, ell_(a.ink_detail_mm))
                DT = (bh_ > a.ink_detail_dL) & OBJ
                DT = cv2.morphologyEx(DT.astype(np.uint8), cv2.MORPH_CLOSE, ell_(0.6)).astype(bool)
                from skimage.measure import label as _lbl, regionprops as _rp
                lb_ = _lbl(DT, connectivity=2); keep_ = np.zeros(lb_.max() + 1, bool)
                sk_ = _skel(DT)
                skl_ = np.bincount(lb_[sk_], minlength=lb_.max() + 1) * a.px
                for r_ in _rp(lb_):
                    keep_[r_.label] = skl_[r_.label] >= a.ink_detail_len_mm
                DT = keep_[lb_]
                if DT[OBJ].mean() > a.ink_detail_max_share:
                    # that much "detail" is texture/pattern (foam, woodcut), not laces: leave it to the colours
                    print(f"ink details off: {DT[OBJ].mean():.0%} of the object would be detail (> {a.ink_detail_max_share:.0%})")
                    DT[:] = False
                # thicken to the minimum printable stroke
                d_t = cv2.distanceTransform((~(_skel(DT))).astype(np.uint8), cv2.DIST_L2, 5)
                DT = DT | ((d_t <= a.ink_detail_w_mm / 2 / a.px) & OBJ)
                # smooth stroke edges (blur + re-threshold): clean cords, not pixel scribbles
                DT = (cv2.GaussianBlur(DT.astype(np.float32), (0, 0), max(0.5, a.ink_detail_smooth_mm / a.px)) > 0.5) & OBJ
                INK = INK | DT
                print(f"ink details: {int(keep_.sum())} thin dark strokes (laces/seams), {DT.mean():.1%} of picture")
        if OBJ is not None and not (ink_on and INK_line_) and a.ink_join_mm > 0:
            # one connected line network: bridge small gaps, round the edges, drop loose crumbs
            from skimage.morphology import remove_small_objects as _rsj, remove_small_holes as _rhj
            rj_ = max(1, int(round(a.ink_join_mm / 2 / a.px)))
            INK = cv2.morphologyEx(INK.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rj_ + 1,) * 2)).astype(bool)
            INK = cv2.GaussianBlur(INK.astype(np.float32), (0, 0), max(0.5, 0.3 / a.px)) > 0.5
            INK = _rhj(INK, max(1, int(a.ink_fill_mm2 / a.px ** 2)))
            INK = _rsj(INK, max(1, int(a.ink_crumb_mm2 / a.px ** 2)))
            print(f"ink joined: gaps < {a.ink_join_mm} mm bridged, crumbs < {a.ink_crumb_mm2} mm^2 dropped")
        g_ink = smooth_polygon(mask_polys(INK, a.px, H), a.smooth_mm)
        # off-ink dark pixels (specks the cleanup removed) take the nearest other colour
        dd_ = np.linalg.norm(lab.reshape(-1, 1, 3) - cents_assign[None], axis=2); dd_[:, dark] = 1e9
        near_ = dd_.argmin(1).reshape(Hp, Wp)
        line_art_ = ink_on and INK_line_
        C = np.where(INK, dark, np.where((C == dark) & line_art_, near_, C)).astype(C.dtype)
        if a.smooth_mm > 0:
            # smooth the other colours' borders (one-hot blur + argmax); the ink keeps its own clean shape
            sig_ = max(0.5, 0.35 * a.smooth_mm / a.px)   # light: keeps thin rims
            stk_ = np.stack([cv2.GaussianBlur(((C == c_) & ~INK).astype(np.float32), (0, 0), sig_)
                             if (c_ != dark or not line_art_) else np.full(C.shape, -1.0, np.float32) for c_ in range(n)])
            C = np.where(INK, dark, stk_.argmax(0)).astype(C.dtype)
        if a.ink_merge:
            # touching parts that print in the same filament become one part (paper texture is not a shape)
            from skimage.measure import label as _label
            Pn = np.zeros_like(P); nxt = 0
            for c_ in range(n):
                lb_, k_ = _label(C == c_, connectivity=1, return_num=True)
                Pn[lb_ > 0] = lb_[lb_ > 0] + nxt - 1; nxt += k_
            P, nP = Pn, nxt
            pc = np.zeros(nP, int)
            pc[P.ravel()] = C.ravel()
            area_px = np.bincount(P.ravel(), minlength=nP).astype(float)
            mean_lab = np.stack([np.bincount(P.ravel(), weights=lab[..., i].ravel(), minlength=nP) for i in range(3)], 1) / np.maximum(area_px, 1)[:, None]
            BL = {}
            print("ink: same-colour parts merged ->", nP, "parts")
        a.scene_outline = 0; a.dividers = 0   # the ink itself is the outline
    if a.background == "solid" and OBJ is not None:
        # plain background: everything outside the main object (and its ink) is one flat surface in the
        # lightest colour (white), no strips
        lt_ = int(np.argmax(cents_assign[:, 0]))
        keep_ = OBJ if INK is None else (OBJ | INK)
        # a coloured backdrop (full-frame art: turquoise behind a portrait) keeps its own colour;
        # otherwise (white / paper / mixed background) the lightest colour
        bgc_ = np.bincount(C[~keep_].ravel(), minlength=len(cents_assign)) if (~keep_).any() else np.zeros(1)
        bg_ = int(np.argmax(bgc_)) if bgc_.sum() and bgc_.max() / bgc_.sum() > a.bg_major else lt_
        C = np.where(keep_, C, bg_).astype(C.dtype)
        a.scene_outline = 0; a.dividers = 0
        print("background: solid", "(lightest colour)" if bg_ == lt_ else f"(backdrop colour {bg_}, {bgc_.max() / bgc_.sum():.0%} of it)")
    cols = [Q.rgb2hex(Q.hex2rgb(p)) for p in palette] if palette else [lab2hex(c) for c in cents]
    if a.print_palette and not palette:
        # clusters come from the photo; each is PRINTED in the closest clean filament colour (one-to-one)
        # closest filament colour per cluster (CIEDE2000, one-to-one); 'basic' = white/black/yellow/red/...
        cols, cents = Q.match_palette(cents, Q.palette_spec(a.print_palette))
        print("print colours:", cols, "from clusters", np.round(cents_assign, 0).tolist())

    # outline colour for flowers: the lightest filament (pale edges on pink); the lightest itself gets the most saturated
    lightest = int(np.argmax(cents[:, 0]))
    sat = max((c for c in range(n) if c not in (dark, lightest)), key=lambda c: np.hypot(cents[c, 1], cents[c, 2]), default=dark)
    contrast = {c: (lightest if c != lightest else sat) for c in range(n)}
    if a.flower_outline == "same":
        contrast = {c: c for c in range(n)}

    if a.blossoms == 2:
        # blossoms = SAM's own round, flower-sized shapes in the pink (most saturated, non-black) colour
        chroma_ = np.hypot(cents[:, 1], cents[:, 2])
        pinkc = max((c for c in range(n) if c != dark), key=lambda c: chroma_[c])
        for p_ in np.nonzero((pc == pinkc) | (np.hypot(mean_lab[:, 1], mean_lab[:, 2]) > 0.6 * chroma_[pinkc]))[0]:
            A = area_px[p_] * a.px ** 2
            if not (a.blossom_area[0] <= A <= a.blossom_area[1]):
                continue
            ys_, xs_ = np.nonzero(P == p_)
            cov_ = np.cov(np.stack([xs_, ys_])) if len(xs_) > 3 else np.eye(2)
            ev_ = np.linalg.eigvalsh(cov_)
            if ev_[0] / max(ev_[1], 1e-9) < a.blossom_round:
                continue
            BL[int(p_)] = (xs_.mean() * a.px, (H - 1 - ys_.mean()) * a.px, math.sqrt(A / math.pi))
        print("blossom parts (from shapes):", len(BL))

    # 3. depth order: colours whose parts are big go to the back
    area = np.bincount(P.ravel(), minlength=nP)
    if a.layer_order:
        order = []
        for x in [t.strip() for t in a.layer_order.split(",") if t.strip()]:
            if x.isdigit():
                order.append(int(x) - 1)
            else:  # a colour: nearest palette entry not yet used
                d_ = [np.linalg.norm(Q.hex2rgb(cols[c]) - Q.hex2rgb(x)) if c not in order else 1e9 for c in range(n)]
                order.append(int(np.argmin(d_)))
        order += [c for c in range(n) if c not in order]
    else:
        med = [np.median(area[pc == c]) if (pc == c).any() else 0 for c in range(n)]
        tot = [(C == c).sum() for c in range(n)]
        order = sorted(range(n), key=lambda c: -(med[c] * 0.5 + 0.5 * tot[c] / max(1, (pc == c).sum())))
        if a.dark_black:
            # front = most saturated colour (blossoms), black (branches) right behind it, the rest by size
            chroma = np.hypot(cents[:, 1], cents[:, 2])
            lightest_ = int(np.argmax(cents[:, 0]))
            cand = [c for c in range(n) if c not in (dark, lightest_)]
            if cand:
                front = max(cand, key=lambda c: chroma[c])
                order = [c for c in order if c not in (front, dark)] + [dark, front]
            else:  # ink on paper only: paper at the back, black lines in front
                order = [c for c in order if c != dark] + [dark]
    if INK is not None:
        paper_ = int(np.argmax([cents[c, 0] if c != dark else -1e9 for c in range(n)]))
        order = [paper_] + [c for c in order if c not in (dark, paper_)] + [dark]   # paper at the back, ink over everything
    rank = {c: i for i, c in enumerate(order)}
    front_c = order[-1]
    top = {c: a.base_h + a.deck * (rank[c] + 1) for c in range(n)}
    print("layers back->front:", [cols[c] for c in order], "floor tops:", [round(top[c], 2) for c in order])

    # exact flowers: parametric 5-petal blossoms fitted to the photo, on the front layer
    #   --flower-fit 1: LoG centres + global fit; 2: cover each blossom shape with stacked flowers
    FL = []
    FM = np.full((Hp, Wp), -1, np.int32)
    if a.flower_fit:
        import flowers as FLW
        if a.flower_fit == 3 or (a.segmenter == "vit" and VFL):
            # flowers from the ViT: deeper first; stack level = deeper flowers overlapping this one
            f_ = Wp / w0
            done = []
            for i_, e in enumerate(sorted(VFL, key=lambda e: e["depth"])):
                cx_, cy_, R_ = e["cx"] * f_, e["cy"] * f_, e["R"] * f_
                lv = sum(1 for (x2, y2, r2) in done if math.hypot(cx_ - x2, cy_ - y2) < 0.8 * (R_ + r2))
                FL.append(dict(cx=cx_, cy=cy_, R=R_, rot=e["rot"], prio=i_ + 1, level=min(lv, a.max_stack - 1)))
                done.append((cx_, cy_, R_))
        elif a.flower_fit == 1:
            from parts import blossom_centers
            up = a.fit_up
            big_ = cv2.resize(img0, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
            cs_ = [(y_ * up, x_ * up, r_ * up) for y_, x_, r_ in blossom_centers(img0)]
            fl_ = FLW.fit_flowers(big_, cs_, min_score=a.fit_min_score, max_overlap=a.fit_overlap, size_bonus=a.fit_size_bonus)
            f_ = Wp / (w0 * up)
            for i_, (cx_, cy_, R_, rot_, sc_) in enumerate(fl_):
                FL.append(dict(cx=cx_ * f_, cy=cy_ * f_, R=R_ * f_, rot=rot_, prio=len(fl_) - i_, level=0))
        else:
            shapes = []
            if a.sam3:
                cache3 = os.path.join(a.cache_dir or a.out, f"sam3v2_{os.path.basename(a.image)}_{a.sam3_prompt.replace(' ', '_')}.npz")
                if os.path.exists(cache3):
                    ms3 = list(np.load(cache3)["M"])
                else:
                    from parts import sam3_masks
                    ms3 = [m for _, m in sam3_masks(img0, a.sam3_prompt)]
                    np.savez_compressed(cache3, M=np.array(ms3) if ms3 else np.zeros((0,) + img0.shape[:2], bool))
                def _solid(m):
                    cs_, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    c_ = max(cs_, key=cv2.contourArea)
                    return cv2.contourArea(c_) / max(1.0, cv2.contourArea(cv2.convexHull(c_)))
                # one blossom per mask: drop whole-crown / cluster masks (too big or not compact)
                amax = a.blossom_area[1] / (a.px * w0 / Wp) ** 2
                ms3 = [m for m in ms3 if 10 <= m.sum() <= amax and _solid(m) > 0.75]
                for m3 in sorted(ms3, key=lambda m: -m.sum()):
                    shapes.append(cv2.resize(m3.astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(bool))
                print("SAM 3 flower instances:", len(shapes))
            else:
                ch_ = np.hypot(mean_lab[:, 1], mean_lab[:, 2])
                isb = (mean_lab[:, 1] > a.blossom_a) & (mean_lab[:, 2] > -0.45 * mean_lab[:, 1]) & (mean_lab[:, 0] > 45)
                Amm = area_px * a.px ** 2
                for p_ in np.nonzero(isb & (Amm >= a.blossom_area[0]) & (Amm <= a.blossom_area[1]))[0]:
                    shapes.append(P == p_)
                shapes.sort(key=lambda m: -m.sum())
            g_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            edge_ = np.hypot(cv2.Sobel(g_, cv2.CV_32F, 1, 0), cv2.Sobel(g_, cv2.CV_32F, 0, 1))
            edge_ = np.clip(edge_ / (np.percentile(edge_, 99) + 1e-6), 0, 1)
            prio = 0
            import hashlib, json as _json
            hkey = hashlib.sha1(np.packbits(np.array(shapes)).tobytes() if shapes else b"").hexdigest()[:16]
            fcache = os.path.join(a.cache_dir or a.out, f"cover_{hkey}_{Wp}x{Hp}_s{a.max_stack}.json")
            if os.path.exists(fcache):
                FL = _json.load(open(fcache))
            else:
                for sm in shapes:  # big shapes first (back), small later (front)
                    for lv, (cx_, cy_, R_, rot_) in enumerate(FLW.cover_part(sm, edge_, max_flowers=a.max_stack)):
                        prio += 1
                        FL.append(dict(cx=float(cx_), cy=float(cy_), R=float(R_), rot=float(rot_), prio=prio, level=lv))
                _json.dump(FL, open(fcache, "w"))
        if a.add_vit_flowers:
            # small exact flowers from the trained ViT where SAM 3 found none (e.g. hill clusters)
            import json as _json
            z_ = np.load(a.add_vit_flowers, allow_pickle=True)
            f_ = Wp / w0
            have = [(f["cx"], f["cy"], f["R"]) for f in FL]
            pmax = max([f["prio"] for f in FL], default=0)
            nadd = 0
            for e in sorted(_json.loads(str(z_["F"])), key=lambda e: e["depth"]):
                cx_, cy_, R_ = e["cx"] * f_, e["cy"] * f_, e["R"] * f_
                if R_ * a.px > a.vit_flower_rmax or R_ * a.px < 0.6:
                    continue
                if any(math.hypot(cx_ - x2, cy_ - y2) < 0.9 * (R_ + r2) for x2, y2, r2 in have):
                    continue
                pmax += 1; nadd += 1
                FL.append(dict(cx=cx_, cy=cy_, R=R_, rot=e["rot"], prio=pmax, level=0))
                have.append((cx_, cy_, R_))
            print("ViT flowers added:", nadd)
        for fd in sorted(FL, key=lambda f: f["prio"]):  # back first, front painted over it
            cv2.fillPoly(FM, [np.round(FLW.flower_outline(fd["cx"], fd["cy"], fd["R"], fd["rot"])).astype(np.int32)], FL.index(fd))
        for i_, fd in enumerate(FL):
            sel = FM == i_
            if sel.sum() < 4:
                fd["col"] = None
                continue
            ml = lab[sel].mean(0)
            fd["col"] = int(np.argmin(np.linalg.norm(cents_assign - ml, axis=1)))
            if fd["col"] == dark:
                fd["col"] = None  # dark pixels under a fitted flower: not a blossom
        FM = np.where(np.isin(FM, [i for i, f in enumerate(FL) if f["col"] is None]), -1, FM)
        P = np.where(FM >= 0, -1, P)
        C = np.where(FM >= 0, -1, C)
        print("fitted flowers:", sum(fd["col"] is not None for fd in FL), "max stack", 1 + max([f["level"] for f in FL], default=0))

    # blossom clusters: pink parts not covered by fitted flowers -> background floor + raised dots at blob centres
    DOTS = {}
    if a.dots_min > 0:
        from parts import blossom_centers
        sc_ = Wp / w0
        bl_ = [(y_ * sc_, x_ * sc_, r_ * sc_) for y_, x_, r_ in blossom_centers(img0, min_r=1, max_r=6, thresh=0.02)]
        kd_ = np.ones((5, 5), np.uint8)
        for p_ in range(nP):
            if pc[p_] != front_c:
                continue
            m_ = (P == p_) & (C >= 0)
            if m_.sum() * a.px ** 2 < a.dots_min:
                continue
            ring_ = (cv2.dilate(m_.astype(np.uint8), kd_) > 0) & ~m_ & (C >= 0) & (C != front_c)
            if ring_.sum() < 3:
                continue
            bg_ = int(np.bincount(C[ring_]).argmax())
            pts_ = [(x_, y_, r_) for y_, x_, r_ in bl_ if 0 <= int(y_) < Hp and 0 <= int(x_) < Wp and m_[int(y_), int(x_)]]
            C[m_] = bg_
            pc[p_] = bg_ if m_.sum() == (P == p_).sum() else pc[p_]
            DOTS[p_] = (m_, bg_, pts_)
        print("blossom-cluster parts -> dots:", len(DOTS), "dots:", sum(len(v[2]) for v in DOTS.values()))

    # amodal extension: a back colour continues under adjacent front colours (closing radius --amodal)
    ext = {}
    r = max(1, int(round(a.amodal / a.px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    for c in range(n):
        F = (C == c).astype(np.uint8)
        front = np.isin(C, [q for q in range(n) if rank[q] > rank[c]])
        ext[c] = F.astype(bool) | (cv2.morphologyEx(F, cv2.MORPH_CLOSE, k).astype(bool) & front)

    items = []  # (colour, polygon, z0, z1, kind)
    # base plate in the back colour
    back = order[0]
    items.append((back, Polygon([(0, 0), (Wp * a.px, 0), (Wp * a.px, Hp * a.px), (0, Hp * a.px)]), 0.0, a.base_h, "base"))
    # floors: each colour's (extended) footprint from the highest lower layer under it up to its top
    for c in order:
        bottom = np.full((Hp, Wp), a.base_h, np.float32)
        for q in order[:rank[c]]:
            bottom[ext[q]] = top[q]
        if INK is not None and c == dark:
            # the ink's floor is the smoothed ink shape itself (no pixel stairs around the line), and it reaches
            # down to whatever is under it (outline beside the object stands on the base, not in the air)
            gi_ = g_ink.buffer(0)
            done_ = None
            for bval in sorted(np.unique(bottom[ext[c] | INK]), reverse=True):
                mb_ = (bottom == bval)
                if mb_.sum() < 1:
                    continue
                gb_ = mask_polys(cv2.dilate(mb_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool), a.px, H)
                piece_ = gi_.intersection(gb_)
                if done_ is not None:
                    piece_ = piece_.difference(done_)
                if not piece_.is_empty and piece_.area > 0.01 and top[c] - bval > 1e-3:
                    items.append((c, piece_, float(bval), top[c], "floor"))
                    done_ = piece_ if done_ is None else done_.union(piece_)
            continue
        for bval in np.unique(bottom[ext[c]]):
            m = ext[c] & (bottom == bval)
            if m.sum() < 4:
                continue
            g = mask_polys(m, a.px, H)
            if not g.is_empty and top[c] - bval > 1e-3:
                items.append((c, g, float(bval), top[c], "floor"))

    flower_geom = []
    if FL:
        import flowers as FLW
        from shapely.affinity import scale as _sc
        tomm_ = lambda xy: np.stack([xy[:, 0] * a.px, (H - 1 - xy[:, 1]) * a.px], 1)
        front_union = Polygon()
        for fd in sorted(FL, key=lambda f: -f["prio"]):  # front first
            if fd["col"] is None:
                continue
            fd["z"] = top[front_c] + a.stack_dz * fd["level"]
            g = Polygon(tomm_(FLW.flower_outline(fd["cx"], fd["cy"], fd["R"], fd["rot"]))).buffer(0)
            vis = g.difference(front_union)
            front_union = unary_union([front_union, g])
            if vis.area < 0.5:
                continue
            flower_geom.append((fd, g, vis))
            items.append((fd["col"], vis, a.base_h, fd["z"], "floor"))

    # 4. strips per part
    rng = np.random.default_rng(a.seed)
    lum = cv2.GaussianBlur(lab[..., 0] / 100.0, (0, 0), 1.0 / a.px)
    field = Q.orientation_field(lab, a.px)
    to_mm = lambda pts_xy: np.stack([pts_xy[:, 0] * a.px, (H - 1 - pts_xy[:, 1]) * a.px], 1)
    ins = max(1, int(round((a.wall / 2 + a.clear) / a.px)))
    kins = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ins + 1,) * 2)
    els = []
    counts = {}

    def lum_at(Pm):
        rr = np.clip(np.round((H - 1) - Pm[:, 1] / a.px).astype(int), 0, H - 1)
        cc = np.clip(np.round(Pm[:, 0] / a.px).astype(int), 0, Wp - 1)
        return float(lum[rr, cc].mean()), cnt_color(rr, cc)

    def cnt_color(rr, cc):
        return int(np.bincount(pix[rr, cc], minlength=n).argmax())

    def add(kind, pts, color, z0, wkind, dome=0.0, center=None, R=None):
        L, _ = lum_at(pts)
        t = wkind + a.h_lum * (L - 0.5) + rng.normal(0, a.h_jitter)
        h = a.h_min + (a.h_max - a.h_min) * float(np.clip(t, 0, 1))
        e = dict(kind=kind, pts=pts, color=color, z0=z0, h=h, dome=dome)
        if center is not None:
            e["center"], e["R"] = center, R
        els.append(e)
        counts[kind] = counts.get(kind, 0) + 1

    def add_poly(kind, poly, color, z0, wkind):
        cxy = np.asarray(poly.centroid.coords)
        L, _ = lum_at(cxy)
        t = wkind + a.h_lum * (L - 0.5) + rng.normal(0, a.h_jitter)
        h = a.h_min + (a.h_max - a.h_min) * float(np.clip(t, 0, 1))
        els.append(dict(kind=kind, poly=poly, color=color, z0=z0, h=h, dome=0.0))
        counts[kind] = counts.get(kind, 0) + 1

    def ring_of(poly):
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda q: q.area)
        r_ = np.asarray(poly.exterior.coords)
        return Q.resample(r_, 0.25)

    def flower(poly, cen, c):
        """Quilled blossom: contrast outline, 5 petals (outline + shaped spiral each), centre post."""
        z0 = top[c]
        cc_ = contrast[c]
        add("blossom_outline", ring_of(poly), cc_, z0, 0.9)
        inner = poly.buffer(-(a.wall + a.clear))
        if inner.is_empty:
            return
        R = math.sqrt(inner.area / math.pi)
        cpt = np.array(cen)
        if not inner.contains(Polygon(np.array(cen) + 0.01 * np.array([[1, 0], [0, 1], [-1, 0]]))):
            cpt = np.asarray(inner.representative_point().coords)[0]
        rc = max(0.45, 0.2 * R)
        if R < a.petal_min_r:  # too small for petals: outline + centre post
            add_poly("blossom_center", Polygon(np.c_[cpt[0] + rc * np.cos(np.linspace(0, 6.28, 16)), cpt[1] + rc * np.sin(np.linspace(0, 6.28, 16))]), cc_, z0, 0.95)
            return
        # orient petals at the directions of largest radius
        bx = np.asarray(inner.exterior.coords) - cpt if not isinstance(inner, MultiPolygon) else np.asarray(max(inner.geoms, key=lambda q: q.area).exterior.coords) - cpt
        th0 = math.atan2(*bx[np.argmax(np.hypot(bx[:, 0], bx[:, 1]))][::-1])
        big = 4 * R + 5
        for i in range(5):
            t1 = th0 + 2 * math.pi * (i - 0.5) / 5; t2 = th0 + 2 * math.pi * (i + 0.5) / 5
            wedge = Polygon([tuple(cpt)] + [(cpt[0] + big * math.cos(t), cpt[1] + big * math.sin(t)) for t in np.linspace(t1, t2, 8)])
            pet = inner.intersection(wedge).difference(Polygon(np.c_[cpt[0] + (rc + a.clear) * np.cos(np.linspace(0, 6.28, 20)), cpt[1] + (rc + a.clear) * np.sin(np.linspace(0, 6.28, 20))]))
            pet = pet.buffer(-(a.wall / 2 + a.clear / 2)).buffer(0)
            if pet.is_empty or pet.area < 0.4:
                continue
            if isinstance(pet, MultiPolygon):
                pet = max(pet.geoms, key=lambda q: q.area)
            pet = pet.buffer(0.3).buffer(-0.3)  # round petal corners
            if pet.is_empty:
                continue
            add("petal", ring_of(pet), c, z0, 0.75)
            sp = shaped_spiral(pet.buffer(-a.wall / 2), a.pitch, min_area=0.3)
            if sp is not None and len(sp) > 4:
                add("petal_coil", sp, c, z0, 0.7, dome=a.h_dome * 0.6, center=np.asarray(pet.centroid.coords)[0], R=math.sqrt(pet.area / math.pi))
        add_poly("blossom_center", Polygon(np.c_[cpt[0] + rc * np.cos(np.linspace(0, 6.28, 16)), cpt[1] + rc * np.sin(np.linspace(0, 6.28, 16))]), cc_, z0, 0.95)

    # dots: one small raised disc per detected blossom (min spacing), in the blossom colour, on the cluster's floor
    for p_, (m_, bg_, pts_) in DOTS.items():
        taken_ = []
        for x_, y_, r_ in sorted(pts_, key=lambda t: -t[2]):
            rmm = float(np.clip(r_ * a.px, a.dot_r[0], a.dot_r[1]))
            cx_, cy_ = x_ * a.px, (H - 1 - y_) * a.px
            if any(math.hypot(cx_ - u, cy_ - v) < rmm + w + 0.35 for u, v, w in taken_):
                continue
            taken_.append((cx_, cy_, rmm))
            th_ = np.linspace(0, 2 * math.pi, 14, endpoint=False)
            add_poly("dot", Polygon(np.c_[cx_ + rmm * np.cos(th_), cy_ + rmm * np.sin(th_)]), front_c, top[bg_], 0.7)
    # contrast outlines along the borders between scene parts (layers3d instances), never black on the lightest
    if OWN is not None and a.scene_outline:
        Lc = cents[:, 0]
        def out_col(c1, c2):
            lo, hi = (c1, c2) if Lc[c1] < Lc[c2] else (c2, c1)
            if lo == dark and hi == lightest:
                lo = max((q for q in range(n) if q not in (dark, lightest)), key=lambda q: -Lc[q], default=lo)
            return lo
        Cn = C.copy(); hole_ = Cn < 0
        if hole_.any():
            _, idx_ = cv2.distanceTransformWithLabels(hole_.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            lut_ = np.zeros(idx_.max() + 1, np.int64); lut_[idx_[~hole_]] = Cn[~hole_]; Cn[hole_] = lut_[idx_[hole_]]
        bnd = np.zeros((Hp, Wp), bool)
        bnd[:-1] |= OWN[:-1] != OWN[1:]; bnd[:, :-1] |= OWN[:, :-1] != OWN[:, 1:]
        bnd &= (FM < 0)
        from skimage.morphology import skeletonize
        nseg = 0
        for Pk, f0, f1 in Q.trace_skeleton(skeletonize(bnd)):
            if len(Pk) < 4:
                continue
            rr_, cc_ = np.round(Pk[:, 0]).astype(int), np.round(Pk[:, 1]).astype(int)
            # colours on both sides: sample a 3-px neighbourhood
            cs_ = []
            for dy_, dx_ in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                cs_.append(Cn[np.clip(rr_ + dy_, 0, Hp - 1), np.clip(cc_ + dx_, 0, Wp - 1)])
            cs_ = np.concatenate(cs_)
            u_ = np.bincount(cs_, minlength=n)
            if (u_ > 0).sum() < 2:
                c1 = c2 = int(u_.argmax())
            else:
                c1, c2 = [int(q) for q in np.argsort(-u_)[:2]]
            oc = out_col(c1, c2) if c1 != c2 else min(range(n), key=lambda q: Lc[q] if (q != dark or Lc[c1] < 50) and q != c1 else 1e9)
            Pm = Q.resample(Q.smooth_poly(to_mm(Pk[:, ::-1].astype(float)), 2.0), 0.3)
            if np.linalg.norm(np.diff(Pm, axis=0), axis=1).sum() < 2.0:
                continue
            zt = max(top[c1], top[c2])
            add("scene_edge", Pm, oc, zt, 1.0)
            nseg += 1
        print("scene outline segments:", nseg)

    if INK is not None:
        kr = max(1, int(round((a.wall / 2 + a.clear) / a.px)))
        INK_keep = cv2.dilate(INK.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1,) * 2)).astype(bool)
    def dense_fill(m, x0, y0, c, z0):
        """Dense quilling: the region is cut into flowing bands (streamlines of the picture), each band into
        cells of varied length; every cell is one quilled shape (outer wall + its own fill): tight coil,
        loose shaped coil (teardrop / marquise / crescent from the cell's own outline), ribbed strips,
        double coil, or nested rings."""
        mi = cv2.erode(m, kins)
        if mi.sum() * a.px ** 2 < a.min_part:
            return
        cnts, _ = cv2.findContours(mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cn in cnts:
            if len(cn) >= 8:
                Qm = Q.resample(Q.smooth_poly(to_mm(cn[:, 0, :].astype(float) + [x0, y0]), 1.5, closed=True), 0.3)
                if len(Qm) >= 6:
                    add("outline", np.vstack([Qm, Qm[:1]]), c, z0, 0.85)
        k1 = max(1, int(round((a.wall / 2 + a.clear) / a.px)))
        free = cv2.erode(mi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k1 + 1,) * 2))
        DSTAT["region"] = DSTAT.get("region", 0) + m.sum() * a.px ** 2
        DSTAT["free"] = DSTAT.get("free", 0) + free.sum() * a.px ** 2
        if free.sum() * a.px ** 2 < 1.0:
            return
        Hh, Ww = free.shape
        import copy as _copy
        ad = _copy.copy(a); ad.flow_min_len = 2.0; ad.curl_prob = 0.0; ad.flow_test = 0.85
        sub_field = tuple(f[y0:y0 + Hh, x0:x0 + Ww] for f in field)
        # 1-2. cells: seeds spread over the region; each pixel joins the nearest seed under a distance stretched
        #      along the picture's flow at that seed -> elongated, flow-aligned cells (eyes, teardrops, segments)
        Jxx, Jxy, Jyy = sub_field[0], sub_field[1], sub_field[2]
        ang_f = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
        st = a.dense_stretch
        cells = np.zeros((Hh, Ww), np.int32); ncell = 0
        cut = np.zeros((Hh, Ww), np.uint8)
        ncc, ccl = cv2.connectedComponents(free, connectivity=4)
        for b in range(1, ncc):
            ys, xs = np.nonzero(ccl == b)
            if len(ys) * a.px ** 2 < 0.8:
                continue
            seeds = []   # (x, y, tx, ty, size)
            def _ok(px_, py_, need):
                for sx, sy, tx, ty, sz in seeds:
                    dx, dy = px_ - sx, py_ - sy
                    u, v = dx * tx + dy * ty, -dx * ty + dy * tx
                    if (u / st) ** 2 + v ** 2 < need(sz) ** 2:
                        return False
                return True
            # pass 1: the big shapes
            for i in rng.permutation(len(ys))[:1500]:
                d_ = rng.uniform(a.dense_cell[0], a.dense_cell[1]) / a.px
                if _ok(xs[i], ys[i], lambda sz: d_):
                    t_ = ang_f[ys[i], xs[i]]
                    seeds.append((xs[i], ys[i], math.cos(t_), math.sin(t_), d_))
            nbig = len(seeds)
            # pass 2: small round coils tucked into the corners between big shapes (size-weighted partition
            # below gives them only a small pocket)
            if a.dense_small > 0 and nbig:
                ntry = 4000
                for i in rng.permutation(len(ys))[:ntry]:
                    ds_ = rng.uniform(0.45, 0.65) * a.dense_cell[0] / a.px
                    if len(seeds) - nbig >= a.dense_small * nbig * 1.5:
                        break
                    if _ok(xs[i], ys[i], lambda sz: 0.48 * sz + 0.35 * ds_):
                        seeds.append((xs[i], ys[i], 1.0, 0.0, ds_))
            S = np.array(seeds, float)
            dx = xs[:, None] - S[None, :, 0]; dy = ys[:, None] - S[None, :, 1]
            u = dx * S[None, :, 2] + dy * S[None, :, 3]; v = -dx * S[None, :, 3] + dy * S[None, :, 2]
            stretch_ = np.where(np.arange(len(S)) < nbig, st, 1.0)[None, :]
            lab_c = np.argmin(((u / stretch_) ** 2 + v ** 2) / (S[None, :, 4] ** 2), axis=1)
            cells[ys, xs] = ncell + 1 + lab_c
            ncell += len(seeds)
        # cell borders: 1 px cut between different cells
        bd = np.zeros_like(cells, bool)
        bd[:-1] |= (cells[:-1] != cells[1:]) & (cells[1:] > 0); bd[:, :-1] |= (cells[:, :-1] != cells[:, 1:]) & (cells[:, 1:] > 0)
        cells[bd] = 0
        nl_, lab2, st2, _ = cv2.connectedComponentsWithStats((cells > 0).astype(np.uint8), connectivity=4)
        if os.environ.get("DENSE_DEBUG") and free.sum() > 20000:
            dbg = (np.random.default_rng(0).integers(60, 255, (cells.max() + 1, 3)) * (np.arange(cells.max() + 1) > 0)[:, None]).astype(np.uint8)[cells]
            dbg[cut > 0] = (0, 0, 255); dbg[(free == 0)] = (40, 40, 40)
            cv2.imwrite(os.path.join(a.out, f"dense_cells_{x0}_{y0}.png"), dbg)
        # 3. one quilled shape per cell
        ids = np.unique(cells[cells > 0])
        objs_ = __import__("scipy.ndimage", fromlist=["find_objects"]).find_objects(cells)
        for k in ids:
            sl = objs_[k - 1]
            if sl is None:
                continue
            ys0, xs0 = sl[0].start, sl[1].start
            cm = np.pad((cells[sl] == k).astype(np.uint8), 2)
            if cm.sum() * a.px ** 2 < 0.6:
                continue
            cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs:
                continue
            cn = max(cs, key=len)[:, 0, :].astype(float) + [x0 + xs0 - 2, y0 + ys0 - 2]
            rw_ = a.dense_ring_wall if a.dense_ring_wall > 0 else a.wall
            DSTAT["cells"] = DSTAT.get("cells", 0) + Polygon(to_mm(cn)).buffer(0).area
            g = Polygon(to_mm(cn)).buffer(0).buffer(-(rw_ / 2 + a.dense_gap / 2), join_style="round")
            if isinstance(g, MultiPolygon):
                g = max(g.geoms, key=lambda q: q.area)
            if g.is_empty or g.area < 0.3:
                continue
            gr = g.buffer(-a.dense_round).buffer(a.dense_round)   # round the corners: teardrops/eyes, not polygons
            if isinstance(gr, MultiPolygon):
                gr = max(gr.geoms, key=lambda q: q.area)
            if not gr.is_empty and gr.area > 0.5 * g.area:
                g = gr
            g = g.simplify(0.05)
            ring = Q.resample(np.asarray(g.exterior.coords), 0.25)
            ring = Q.smooth_poly(ring, a.dense_ring_smooth / 0.25, closed=True)
            add("cell_ring", np.vstack([ring, ring[:1]]), c, z0, 0.8)
            if a.dense_ring_wall > 0:
                els[-1]["wall"] = a.dense_ring_wall
            if a.dense_h > 0:
                els[-1]["h"] = a.dense_h
            if a.dense_fill == "swirl":
                # inside the cell wall: one smooth strip swirling to the centre, each turn a smaller copy of the cell
                sw_ = a.dense_wall if a.dense_wall > 0 else a.wall
                pitch_ = sw_ + a.dense_clear if a.dense_pitch <= 0 else a.dense_pitch
                start_ = (rw_ + sw_) / 2 + a.dense_clear       # wall centre -> first swirl turn centre
                gs = Polygon(ring).buffer(0).buffer(-start_, join_style="round")
                shift_ = rng.uniform(a.swirl_shift[0], a.swirl_shift[1]) if rng.random() < a.swirl_teardrop else 0.0
                sp = polar_swirl(gs, pitch_, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner, shift=shift_,
                                 loose=a.swirl_loose, hole=bool(a.swirl_hole), alpha=a.swirl_alpha, tip_ratio=a.swirl_tip,
                                 core=a.swirl_core) if not gs.is_empty else None
                if (sp is None or len(sp) <= 4) and shift_ > 0 and not gs.is_empty:   # no room for a teardrop core
                    sp = polar_swirl(gs, pitch_, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner, alpha=a.swirl_alpha,
                                     loose=a.swirl_loose, hole=bool(a.swirl_hole), core=a.swirl_core)
                if sp is not None and len(sp) > 4 and self_overlap(sp, sw_ + 0.6 * a.dense_clear) > 0.04:
                    # turns cross somewhere: rebuild with the safe settings (centred core, shape-keeping spacing)
                    SWIRL_STATS.append(-1.0)
                    sp = polar_swirl(gs, pitch_, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner, alpha=0.75,
                                     core=a.swirl_core, fill_core=False)
                    if sp is not None and self_overlap(sp, sw_ + 0.6 * a.dense_clear) > 0.04:
                        sp = None
                if sp is not None and len(sp) > 4 and a.turn_gap > 0 and turn_pinch(sp, sw_, a.turn_gap) > 0.02:
                    # turns squeezed closer than the slicer can keep apart: centred, then wider spacing
                    SWIRL_STATS.append(-2.0)
                    sp_orig_ = sp
                    sp = None
                    for pf_, al_ in ((1.0, 0.75), (1.25, 0.75), (1.5, 0.75)):
                        cand_ = polar_swirl(gs, pitch_ * pf_, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner,
                                            alpha=al_, core=a.swirl_core, fill_core=False)
                        if cand_ is not None and len(cand_) > 4 and turn_pinch(cand_, sw_, a.turn_gap) <= 0.02:
                            sp = cand_
                            break
                    if sp is None:   # keep the outer turns of the first swirl, drop only its squeezed core
                        sp = trim_pinch(sp_orig_, sw_, a.turn_gap)
                if (sp is None or len(sp) <= 4) and not gs.is_empty:   # small cell: tightly rolled coil
                    sp = polar_swirl(gs, pitch_, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner, core=0.15)
                    if sp is not None and a.turn_gap > 0 and turn_pinch(sp, sw_, a.turn_gap) > 0.02:
                        sp = polar_swirl(gs, pitch_ * 1.4, smooth_deg=a.swirl_round, inner_deg=a.swirl_round_inner, core=0.3)
                        if sp is not None and turn_pinch(sp, sw_, a.turn_gap) > 0.02:
                            sp = None
                if (sp is None or len(sp) <= 4) and not gs.is_empty and a.swirl_offset_fallback:
                    # the radial swirl cannot keep its turns apart here: wind the cell's own inward offsets instead
                    # (constant spacing everywhere, so nothing squeezes); one strip per lobe
                    offs_ = []
                    for pf_ in (1.0, 1.2):
                        offs_ = [trim_pinch(q, sw_, a.turn_gap) for q in spiral_all(gs, pitch_ * pf_)
                                 if q is not None and len(q) > 4]
                        offs_ = [q for q in offs_ if q is not None and len(q) > 4]
                        if offs_:
                            break
                    if offs_:
                        for q_ in offs_[1:]:
                            add("dense_swirl", q_, c, z0, 0.72)
                            els[-1]["wall"] = sw_
                            if a.dense_h > 0:
                                els[-1]["h"] = a.dense_h
                        sp = offs_[0]
                        SWIRL_STATS.append(-3.0)
                if sp is not None and len(sp) > 4:
                    add("dense_swirl", sp, c, z0, 0.72)   # flat top: one continuous strip
                    els[-1]["wall"] = sw_
                    if a.dense_h > 0:
                        els[-1]["h"] = a.dense_h
                    SWIRL_STATS.append(getattr(polar_swirl, "last_turns", 0.0))
                else:
                    SWIRL_STATS.append(0.0)
                if sp is not None and len(sp) > 4:
                    pass
                elif not gs.is_empty and len(Q.poly_list(gs)):
                    # too narrow to wind: one strip down the cell's middle (closed eye / vein)
                    from shapely.geometry import LineString as _LS
                    gp = max(Q.poly_list(gs), key=lambda q: q.area)
                    xy = np.asarray(gp.minimum_rotated_rectangle.exterior.coords)[:4]
                    e1, e2 = np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])
                    ax_ = (xy[1] - xy[0]) if e1 >= e2 else (xy[2] - xy[1]); ax_ = ax_ / (np.linalg.norm(ax_) + 1e-9)
                    cc_ = np.asarray(gp.representative_point().coords)[0]
                    vn = _LS([cc_ - ax_ * 50, cc_ + ax_ * 50]).intersection(gp)
                    for piece in getattr(vn, "geoms", [vn]):
                        if not piece.is_empty and piece.length >= 0.6:
                            add("dense_vein", Q.resample(np.asarray(piece.coords), 0.2), c, z0, 0.72)
                            els[-1]["wall"] = sw_
                            if a.dense_h > 0:
                                els[-1]["h"] = a.dense_h
                continue
            inner = g.buffer(-a.dense_pitch, join_style="round")
            if os.environ.get("DENSE_DEBUG"):
                print("CELL", round(Polygon(to_mm(cn)).buffer(0).area, 2), round(g.area, 2), round(inner.area, 2))
            if inner.is_empty or inner.area < 0.25:
                continue
            if isinstance(inner, MultiPolygon):
                inner = max(inner.geoms, key=lambda q: q.area)
            mr = inner.minimum_rotated_rectangle
            xy = np.asarray(mr.exterior.coords)[:4]
            e1, e2 = np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])
            elong = min(e1, e2) / max(e1, e2, 1e-6)
            axis = (xy[1] - xy[0]) if e1 >= e2 else (xy[2] - xy[1])
            axis = axis / (np.linalg.norm(axis) + 1e-9)
            nrm = np.array([-axis[1], axis[0]])
            L_ = max(e1, e2)
            cen = np.asarray(inner.centroid.coords)[0]
            pitch = a.dense_pitch * rng.uniform(1.0, 1.2)
            r_ = rng.random()
            if elong > 0.65:
                kind = "coil" if r_ < 0.7 else "nested"
            elif elong < 0.45 and r_ < 0.2:
                kind = "double_coil"
            elif r_ < 0.4:
                kind = "coil"
            elif r_ < 0.75:
                kind = "nested"
            else:
                kind = "ribbed"
            if a.dense_fill == "swirl":
                kind = "swirl"
            if not fill_cell(kind, inner, pitch, axis, nrm, L_, c, z0):
                fill_cell("nested", inner, pitch, axis, nrm, L_, c, z0)

    def fill_cell(kind, inner, pitch, axis, nrm, L_, c, z0):
        """Fill a quilled cell to its centre. coil: one strip wound along the cell's own outline (teardrop /
        eye / crescent coils); nested: closed contour-parallel strips (leaf-like) + a vein on long cells;
        ribbed: parallel strips along the cell's long axis; double_coil: the cell split across, a coil each."""
        from shapely.geometry import LineString as _LS
        ctr = np.asarray(inner.centroid.coords)[0]
        if kind == "swirl":
            sps = spiral_all(inner, pitch)
            for sp in sps:
                if len(sp) > 4:
                    add("dense_swirl", sp, c, z0, 0.72, dome=0.5 * a.h_dome, center=ctr, R=math.sqrt(inner.area / math.pi))
            return len(sps) > 0
        if kind == "coil":
            sp = shaped_spiral(inner.buffer(pitch, join_style="round"), pitch, min_area=0.05)
            if sp is None or len(sp) <= 4:
                return False
            add("dense_coil", sp, c, z0, 0.72, dome=0.6 * a.h_dome, center=ctr, R=math.sqrt(inner.area / math.pi))
            return True
        if kind == "nested":
            rr_ = inner; k = 0
            while not rr_.is_empty and rr_.area > 0.15 and k < 30:
                for pg in Q.poly_list(rr_):
                    q_ = Q.resample(np.asarray(pg.exterior.coords), 0.25)
                    if len(q_) > 3:
                        add("dense_nested", np.vstack([q_, q_[:1]]), c, z0, 0.68 - 0.01 * k)
                last = rr_
                rr_ = rr_.buffer(-pitch, join_style="round"); k += 1
            # centre: a short vein along the long axis of what is left
            lp = max(Q.poly_list(last), key=lambda q: q.area)
            vc = np.asarray(lp.centroid.coords)[0]
            vein = _LS([vc - axis * L_, vc + axis * L_]).intersection(lp.buffer(-0.15))
            for piece in getattr(vein, "geoms", [vein]):
                if not piece.is_empty and piece.length >= 0.8:
                    add("dense_vein", Q.resample(np.asarray(piece.coords), 0.25), c, z0, 0.7)
            return True
        if kind == "ribbed":
            n_ = 0
            for t in np.arange(-L_, L_ + 1e-6, pitch):
                ln = _LS([ctr + nrm * t - axis * L_, ctr + nrm * t + axis * L_]).intersection(inner)
                for piece in getattr(ln, "geoms", [ln]):
                    if not piece.is_empty and piece.length >= 0.6:
                        add("dense_ribbed", Q.resample(np.asarray(piece.coords), 0.25), c, z0, 0.6 + 0.08 * rng.random())
                        n_ += 1
            return n_ > 0
        if kind == "double_coil":
            from shapely.ops import split as _split
            parts_ = [hv for hv in getattr(_split(inner, _LS([ctr - nrm * L_, ctr + nrm * L_])), "geoms", [])]
            if len(parts_) < 2:
                return False
            ok = False
            for hv in parts_:
                hv = hv.buffer(-a.wall * 0.6)
                for hp in Q.poly_list(hv):
                    if hp.area < 0.2:
                        continue
                    if not fill_cell("coil", hp, pitch, axis, nrm, L_, c, z0):
                        fill_cell("nested", hp, pitch, axis, nrm, L_, c, z0)
                    ok = True
            return ok
        return False

    if INK is not None:
        # thick black areas inside the object get the dense fill too; thin lines (and the outline) stay solid
        DK = None
        if a.dense and OBJ is not None:
            rt_ = max(1, int(round(a.thin_mm / 2 / a.px)))
            dk_ = cv2.morphologyEx(INK.astype(np.uint8), cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rt_ + 1,) * 2)).astype(bool)
            if a.obj_outline:
                dk_ &= ~band_
            dk_ &= OBJ
            from skimage.morphology import remove_small_objects as _rso
            dk_ = _rso(dk_, max(1, int(4.0 / a.px ** 2)))
            DK = dk_ if dk_.any() else None
        solid_ = g_ink
        if DK is not None:
            solid_ = g_ink.difference(mask_polys(DK, a.px, H)).buffer(0)
        for gg in Q.poly_list(solid_):
            if gg.area >= 0.3:
                add_poly("ink", gg, dark, top[dark], 1.0)
        if DK is not None:
            nlab_, lab_, st_, _ = cv2.connectedComponentsWithStats(DK.astype(np.uint8), connectivity=8)
            for k_ in range(1, nlab_):
                bx, by, bw, bh, _ = st_[k_]
                x0_, y0_ = max(0, bx - 3), max(0, by - 3)
                x1_, y1_ = min(Wp, bx + bw + 3), min(Hp, by + bh + 3)
                dense_fill((lab_[y0_:y1_, x0_:x1_] == k_).astype(np.uint8), x0_, y0_, dark, top[dark])
            print("dense black regions:", nlab_ - 1)
    for p in range(nP):
        m_part = P == p
        for dense_, sel_ in ((False, ~OBJ), (True, OBJ)) if OBJ is not None else ((False, None),):
            if a.background == "solid" and OBJ is not None and not dense_:
                continue   # background stays a flat surface
            m_full = m_part if sel_ is None else (m_part & sel_)
            if INK is not None:
                if pc[p] == dark:
                    continue
                m_full = m_full & ~INK_keep
            if not m_full.any():
                continue
            if p in DOTS and (P == p).sum() == DOTS[p][0].sum():
                # whole part is a blossom cluster: plain floor (already) + dots; strips would hide the dots
                continue
            yy, xx = np.nonzero(m_full)
            y0, y1, x0, x1 = max(0, yy.min() - 3), min(Hp, yy.max() + 4), max(0, xx.min() - 3), min(Wp, xx.max() + 4)
            m = m_full[y0:y1, x0:x1].astype(np.uint8)
            c = int(pc[p])
            z0 = top[c]
            if p in BL and a.flowers:
                g = mask_polys(m_full, a.px, H).buffer(-(a.wall / 2 + a.clear / 2))
                if isinstance(g, MultiPolygon):
                    g = max(g.geoms, key=lambda q: q.area)
                if not g.is_empty and g.area > 1.0:
                    flower(g.simplify(0.05), BL[p][:2], c)
                    continue
            if m.sum() * a.px ** 2 < a.post_max:
                # tiny part (petal speck, distant tree): keep it as a solid post in its own colour
                g = mask_polys(m_full, a.px, H).buffer(-a.clear / 2)
                for gg in Q.poly_list(g.buffer(0)):
                    if gg.area >= 0.12:
                        add_poly("post", gg, c, z0, 0.6)
                continue
            if a.thin_mm > 0:
                dtm = cv2.distanceTransform(m, cv2.DIST_L2, 5)
                if 2 * dtm.max() * a.px < a.thin_mm and m.sum() * a.px ** 2 > a.min_part:
                    from skimage.morphology import skeletonize
                    for Pk, f0, f1 in Q.trace_skeleton(skeletonize(m.astype(bool))):
                        Pm = to_mm(Pk[:, ::-1] + [x0, y0])
                        if len(Pm) < 3:
                            continue
                        Pm = Q.resample(Q.smooth_poly(Pm, 1.5), 0.25)
                        if np.linalg.norm(np.diff(Pm, axis=0), axis=1).sum() >= 1.5:
                            add("scroll", Pm, c, z0, 0.65)
                    continue
            if dense_ and a.dense:
                dense_fill(m, x0, y0, c, z0)
                continue
            mi = cv2.erode(m, kins)
            if mi.sum() * a.px ** 2 < a.min_part:
                g = mask_polys(m_full, a.px, H).buffer(-a.clear / 2)
                for gg in Q.poly_list(g.buffer(0)):
                    if gg.area >= 0.12:
                        add_poly("post", gg, c, z0, 0.6)
                continue
            cnts, _ = cv2.findContours(mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cn in cnts:
                if len(cn) < 8:
                    continue
                Ppx = cn[:, 0, :].astype(float) + [x0, y0]
                Qm = Q.resample(Q.smooth_poly(to_mm(Ppx), 1.5, closed=True), 0.3)
                if len(Qm) < 6:
                    continue
                ring = np.vstack([Qm, Qm[:1]])
                add("outline", ring, c, z0, 0.85)
                poly = Polygon(Qm).buffer(0)
                if poly.is_empty:
                    continue
                if poly.area < a.small_part:
                    sp = shaped_spiral(poly, a.pitch)
                    if sp is not None and len(sp) > 4:
                        cen = np.asarray(poly.centroid.coords)[0]
                        Rr = math.sqrt(poly.area / math.pi)
                        add("coil", sp, c, z0, 0.7, dome=a.h_dome, center=cen, R=Rr)
                else:
                    inner = cv2.erode(mi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                                      iterations=max(1, int(round(a.pitch * 0.6 / a.px))))
                    if inner.sum() < 10:
                        continue
                    sub_field = tuple(f[y0:y1, x0:x1] for f in field)
                    lines, _ = Q.flow_fill(inner, sub_field, a.px, a.flow_sep, a, rng)
                    for Lp, _, _ in lines:
                        Pm = Q.smooth_poly(to_mm(Lp + [x0, y0]), 2)
                        col = c
                        if a.mix:
                            rr = np.clip(np.round((H - 1) - Pm[:, 1] / a.px).astype(int), 0, H - 1)
                            cc = np.clip(np.round(Pm[:, 0] / a.px).astype(int), 0, Wp - 1)
                            col = cnt_color(rr, cc)
                        add("flow", Pm, col, z0, 0.45)
    for fd, g, vis in flower_geom:
        c = fd["col"]; cc_ = contrast[c]; z0 = fd["z"]
        R_mm = fd["R"] * a.px
        cen = np.array([fd["cx"] * a.px, (H - 1 - fd["cy"]) * a.px])
        rc = max(0.5, 0.17 * R_mm)
        # petals in mm (y flipped -> rotation sign flips)
        pets = FLW.petal_polys(cen[0], cen[1], R_mm, -fd["rot"], inner=rc + a.clear)
        for pp in pets:
            pet = Polygon(pp).buffer(0).intersection(vis).buffer(-(a.wall / 2 + a.clear / 2))
            if isinstance(pet, MultiPolygon):
                pet = max(pet.geoms, key=lambda q: q.area)
            if pet.is_empty or pet.area < 0.5:
                continue
            add("petal", ring_of(pet), cc_, z0, 0.8)  # each petal outlined in the contrast colour
            inner_ = pet.buffer(-(a.wall + a.clear * 0.5))
            if not inner_.is_empty and inner_.area > 0.4:
                sp = shaped_spiral(inner_, a.pitch, min_area=0.2)
                ring2 = ring_of(inner_)
                add("petal_fill", ring2, c, z0, 0.72)
                if sp is not None and len(sp) > 4:
                    add("petal_coil", sp, c, z0, 0.7, dome=a.h_dome * 0.5, center=np.asarray(inner_.centroid.coords)[0], R=math.sqrt(inner_.area / math.pi))
        circ = Polygon(np.c_[cen[0] + rc * np.cos(np.linspace(0, 6.28, 16)), cen[1] + rc * np.sin(np.linspace(0, 6.28, 16))])
        if vis.contains(circ.centroid):
            add_poly("blossom_center", circ.intersection(vis), cc_, z0, 0.95)

    if a.dividers:
        backc = order[0]
        nonblack = [c for c in range(n) if c != dark and c != lightest]
        if a.divider_color == "pink":
            divc = sat
        else:  # darkest non-black, non-lightest colour (brown): never black on the pale sky/river
            divc = min(nonblack, key=lambda c: cents[c, 0]) if nonblack else sat
        bigm = np.zeros_like(P, bool)
        for p in np.nonzero((pc == backc) & (area_px * a.px ** 2 > a.divider_area))[0]:
            bigm |= P == p
        bigm = cv2.morphologyEx(bigm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bigm = cv2.erode(bigm, kins)
        cnts, _ = cv2.findContours(bigm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        Wmm_, Hmm_ = Wp * a.px, Hp * a.px
        for cn in cnts:
            if len(cn) < 20:
                continue
            Qm = Q.resample(Q.smooth_poly(to_mm(cn[:, 0, :].astype(float)), 2.0, closed=True), 0.3)
            # drop the parts of the ring that run along the picture frame
            onframe = (Qm[:, 0] < 1.0) | (Qm[:, 0] > Wmm_ - 1.0) | (Qm[:, 1] < 1.0) | (Qm[:, 1] > Hmm_ - 1.0)
            Qc = np.vstack([Qm, Qm[:1]]); ok = np.append(~onframe, ~onframe[0])
            run = []
            for i_, pt in enumerate(Qc):
                if ok[i_]:
                    run.append(pt)
                elif len(run) > 1:
                    if len(run) * 0.3 >= 3: add("divider", np.array(run), divc, top[backc], 1.0)
                    run = []
            if len(run) * 0.3 >= 3:
                add("divider", np.array(run), divc, top[backc], 1.0)
    if a.dark_black and n >= 3:
        nb = [c for c in range(n) if c not in (dark, lightest)]
        repl = min(nb, key=lambda c: cents[c, 0]) if nb else lightest
        for e in els:
            if e["color"] == dark and abs(e["z0"] - top[lightest]) < 1e-6:
                e["color"] = repl  # no black lines on white/pale
    if OBJ is not None and a.dense:
        dk_ = [Q.element_geom(e, a.wall) for e in els if e["kind"] == "cell_ring" or e["kind"].startswith("dense_")]
        dk_ = [g for g in dk_ if g is not None and not g.is_empty]
        if dk_:
            cov_ = unary_union(dk_).area / max(1e-6, OBJ.sum() * a.px ** 2)
            print(f"dense coverage: {cov_:.1%} of the main object covered by strips")
            print("dense area budget (mm^2): object %.0f, dense regions %.0f, free after margins %.0f, cells %.0f, strips %.0f" % (
                OBJ.sum() * a.px ** 2, DSTAT.get("region", 0), DSTAT.get("free", 0), DSTAT.get("cells", 0), unary_union(dk_).area))
    if SWIRL_STATS:
        nre_ = sum(1 for v in SWIRL_STATS if v == -1.0)
        st_ = np.array([v for v in SWIRL_STATS if v not in (-1.0, -2.0, -3.0)])
        print(f"cells wound by offset spiral (fallback): {sum(1 for v in SWIRL_STATS if v == -3.0)}")
        print(f"swirls rebuilt for self-overlap: {nre_}, for squeezed turns: {sum(1 for v in SWIRL_STATS if v == -2.0)}")
        print(f"swirl cells: {len(st_)}, mean turns {st_.mean():.2f}, median {np.median(st_):.2f}, cells with >=2 turns {np.mean(st_ >= 2):.0%}, no swirl {np.mean(st_ == 0):.0%}")
    if a.smooth_mm > 0:
        smooth_elements(els, a.smooth_mm)
    print("elements:", counts)
    for e in els:
        for g, hq in Q.element_pieces(e, a.wall, a.h_step):
            if g is not None and not g.is_empty:
                items.append((e["color"], g, e["z0"], round(e["z0"] + hq, 3), e["kind"]))
    if LAY is not None and a.layer_dz > 0 and LAY.max() > 0:
        if INK is not None:
            # a stroke sits wholly on the higher scene layer beside it (no height step along the line)
            kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 3,) * 2)
            zone = cv2.dilate(INK.astype(np.uint8), kk).astype(bool)
            LAY = LAY.copy(); LAY[zone] = cv2.dilate(LAY.astype(np.uint8), kk)[zone]
        items = layer_shift(items, LAY, C, a, H)
    if a.backing == "silhouette" and OBJ is not None:
        # no backing outside the subject: base + every floor/strip clipped to the object's outline (its black
        # outline included), holes filled so it stays solid behind the subject; small gaps closed into one piece
        from scipy.ndimage import binary_fill_holes as _bfh
        from skimage.measure import label as _lb
        S_ = OBJ | (INK if INK is not None else False)
        rj_ = max(1, int(round(a.backing_join_mm / 2 / a.px)))
        S_ = cv2.morphologyEx(S_.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rj_ + 1,) * 2)).astype(bool)
        S_ = _bfh(S_)
        lb_, k_ = _lb(S_, return_num=True, connectivity=2)
        if k_ > 1:
            ar_ = np.bincount(lb_.ravel())[1:] * a.px ** 2
            keep_ = 1 + np.nonzero(ar_ >= a.backing_min_mm2)[0]
            print(f"backing: {k_} pieces, areas {np.round(np.sort(ar_)[::-1][:6], 0).tolist()} mm^2; dropping {int((ar_ < a.backing_min_mm2).sum())} below {a.backing_min_mm2} mm^2")
            S_ = np.isin(lb_, keep_)
        sil_ = smooth_polygon(mask_polys(S_, a.px, H), a.smooth_mm).buffer(0)
        clipped = []
        for c, g, z0, z1, kind in items:
            gi = sil_ if kind == "base" else g.intersection(sil_)
            if kind == "base" and a.backing_color == "outline":
                c = dark     # hairlines/notches that show the plate read as part of the black outline
            if not gi.is_empty and gi.area > 0.01:
                clipped.append((c, gi, z0, z1, kind))
        items = clipped
        print(f"backing: silhouette, {len(Q.poly_list(sil_))} piece(s), {sil_.area:.0f} mm^2 (picture {Wp * a.px * Hp * a.px:.0f} mm^2)")
    return items, cols, order, top, counts, (Wp * a.px, Hp * a.px), P, C


def ink_mask(lab, L_ink, L_paper, a):
    """Line-art ink as one clean mask (working px):
    threshold half way between ink and paper -> close gaps < ink_gap_mm (attach strokes) -> fill paper pockets
    < ink_fill_mm2 enclosed by ink (space between two lines = ink) -> min stroke width = the stroke width at the
    bottom of the drawing (thinner strokes grow to it) -> light blur + re-threshold (no pixel stairs)."""
    from skimage.morphology import skeletonize, remove_small_holes, remove_small_objects
    px = a.px
    ink = lab[..., 0] < 0.5 * (L_ink + L_paper)
    ink = remove_small_objects(ink, max(2, int(0.15 / px ** 2)))
    r = max(1, int(round(a.ink_gap_mm / 2 / px)))
    disk = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, disk(r)).astype(bool)
    ink = remove_small_holes(ink, max(1, int(a.ink_fill_mm2 / px ** 2)))
    sk = skeletonize(ink)
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    ys = np.nonzero(ink.any(1))[0]
    y0, y1 = ys.min(), ys.max()
    band = np.zeros_like(ink); band[int(y1 - a.ink_bottom * (y1 - y0)):y1 + 1] = True
    vals = dt[sk & band]
    w_meas = 2 * float(np.median(vals)) * px if len(vals) else 0.0
    w_mm = max(w_meas, a.ink_min_mm)
    print(f"ink: measured bottom stroke {w_meas:.2f} mm")
    rmin = w_mm / 2 / px
    thin = sk & (dt < rmin)
    grow = cv2.distanceTransform((~thin).astype(np.uint8), cv2.DIST_L2, 5) <= rmin
    ink = ink | grow
    sig = max(0.5, 0.35 * a.smooth_mm / px)
    ink = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sig) > 0.5
    ink = remove_small_holes(ink, max(1, int(a.ink_fill_mm2 / px ** 2)))
    print(f"ink: stroke width from bottom {w_mm:.2f} mm, gap close {a.ink_gap_mm} mm, holes < {a.ink_fill_mm2} mm^2 filled")
    return ink, (w_mm, w_meas)


def smooth_polygon(g, smooth_mm, step=0.2):
    """Gaussian-smooth every ring of a (multi)polygon along its arc length."""
    if smooth_mm <= 0 or g.is_empty:
        return g
    from scipy.ndimage import gaussian_filter1d
    def sm(ring):
        P = np.asarray(ring.coords)[:-1]
        if len(P) < 6:
            return P
        R = Q.resample(np.vstack([P, P[:1]]), step)[:-1]
        sig = min(smooth_mm, 0.15 * len(R) * step) / step
        return np.stack([gaussian_filter1d(R[:, i], sig, mode="wrap") for i in range(2)], 1)
    out = []
    for p in Q.poly_list(g):
        q = Polygon(sm(p.exterior), [sm(h) for h in p.interiors if Polygon(h).area > 0.3]).buffer(0)
        if not q.is_empty:
            out.append(q)
    return unary_union(out) if out else g


SMOOTH_FULL = {"outline", "scene_edge", "divider"}          # boundary tracings: pixel stairs -> smooth curves
SMOOTH_HALF = {"scroll", "flow"}                             # keep their curls, only take out the jitter


def smooth_elements(els, smooth_mm, step=0.2):
    """Gaussian-smooth strip centre lines (arc-length sigma in mm). Small shapes (petals, coils, dots) keep theirs;
    a path is closed when its ends meet.  Polygon elements are rounded by an open/close of smooth_mm/2."""
    from scipy.ndimage import gaussian_filter1d
    for e in els:
        k = e["kind"]
        if "pts" in e and (k in SMOOTH_FULL or k in SMOOTH_HALF):
            P = np.asarray(e["pts"], float)
            if len(P) < 4:
                continue
            closed = np.linalg.norm(P[0] - P[-1]) < 0.6
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            sig_mm = smooth_mm if k in SMOOTH_FULL else 0.5 * smooth_mm
            sig_mm = min(sig_mm, L / 6)  # short strips stay their shape
            if sig_mm < step:
                continue
            R = Q.resample(np.vstack([P, P[:1]]) if closed else P, step)
            if closed:
                R = R[:-1]
            S = np.stack([gaussian_filter1d(R[:, i], sig_mm / step, mode="wrap" if closed else "nearest") for i in range(2)], 1)
            if closed:
                S = np.vstack([S, S[:1]])
            else:
                S[0], S[-1] = P[0], P[-1]
            e["pts"] = S
        elif "poly" in e and k in SMOOTH_FULL | {"part", "floor"}:
            r = smooth_mm / 2
            g = e["poly"].buffer(r).buffer(-2 * r).buffer(r)
            if not g.is_empty and g.area > 0.5 * e["poly"].area:
                e["poly"] = g


def separate_strips(items, gap=0.2, min_w=0.32):
    """Same-colour strips that nearly touch get merged by the slicer into blobs it prints as many short broken
    beads.  Keep a clear gap: spirals win, rims/outline-adjacent strips give way, then drop slivers too thin
    to print (they would be printed as gaps anyway)."""
    from shapely.ops import unary_union
    pri = {"ink": 0, "outline": 0, "dense_swirl": 1, "dense_vein": 1, "scroll": 2, "post": 2, "cell_ring": 3}
    out = [it for it in items if it[4] in ("floor", "base")]
    strips = [it for it in items if it[4] not in ("floor", "base")]
    cut_area = 0.0; dropped = 0
    for c in sorted({it[0] for it in strips}):
        mine = sorted([it for it in strips if it[0] == c], key=lambda it: (pri.get(it[4], 2), -it[1].area))
        acc = []
        for cc, g, z0, z1, kind in mine:
            g2 = g
            if acc and pri.get(kind, 2) > 0:
                near = [a for a in acc if a.bounds[0] - gap <= g.bounds[2] and a.bounds[2] + gap >= g.bounds[0]
                        and a.bounds[1] - gap <= g.bounds[3] and a.bounds[3] + gap >= g.bounds[1] and a.distance(g) < gap]
                if near:
                    g2 = g.difference(unary_union(near).buffer(gap, quad_segs=4))
                    if pri.get(kind, 2) > 0 and kind not in ("ink", "outline"):
                        g2 = g2.buffer(-min_w / 2, quad_segs=4).buffer(min_w / 2, quad_segs=4).intersection(g)
                    g2 = g2.buffer(0)
            cut_area += g.area - g2.area
            keep = [q for q in Q.poly_list(g2) if q.area > 0.3]
            if not keep:
                dropped += 1
                continue
            from shapely.geometry import MultiPolygon
            g2 = keep[0] if len(keep) == 1 else MultiPolygon(keep)
            out.append((cc, g2, z0, z1, kind))
            acc.append(g2)
    print(f"strip separation: gap {gap} mm, trimmed {cut_area:.0f} mm^2 of strip, {dropped} strips dropped")
    return out


def ground_items(items, Wmm, Hmm, px=0.2, dz=0.2, H=None):
    """No floating regions: wherever material at some height has nothing directly under it, add a filler of the
    same colour from the top of the material below (or the bed) up to it.  Hidden under the piece above."""
    W, Hh = int(np.ceil(Wmm / px)) + 2, int(np.ceil(Hmm / px)) + 2
    zmax = max(z1 for _, _, _, z1, _ in items)
    nz = int(np.ceil(zmax / dz)) + 1
    occ = np.zeros((nz, Hh, W), bool)
    col = np.full((nz, Hh, W), -1, np.int16)

    def raster(g):
        m = np.zeros((Hh, W), np.uint8)
        for q in Q.poly_list(g):
            ext = np.round(np.asarray(q.exterior.coords) / px).astype(np.int32); ext[:, 1] = Hh - 1 - ext[:, 1]
            cv2.fillPoly(m, [ext], 1)
            for r in q.interiors:
                hh = np.round(np.asarray(r.coords) / px).astype(np.int32); hh[:, 1] = Hh - 1 - hh[:, 1]
                cv2.fillPoly(m, [hh], 0)
        return m.astype(bool)

    for c, g, z0, z1, kind in items:
        m = raster(g)
        k0, k1 = int(round(z0 / dz)), int(round(z1 / dz))
        for k in range(k0, max(k0 + 1, k1)):
            occ[k] |= m
            col[k][m] = c
    # highest occupied level strictly below k for each pixel, scanning upward
    below_top = np.zeros((Hh, W), np.int32)        # first free level above the stack under the pixel (0 = bed)
    fills = {}
    for k in range(nz):
        u = occ[k] & (below_top < k)               # material at k with a gap under it
        if k > 0:
            u &= ~occ[k - 1]
        if u.any():
            # group by (bottom level, colour)
            for b in np.unique(below_top[u]):
                ub = u & (below_top == b)
                for c in np.unique(col[k][ub]):
                    m = ub & (col[k] == c)
                    if m.sum():
                        fills.setdefault((int(b), k, int(c)), np.zeros((Hh, W), bool))
                        fills[(int(b), k, int(c))] |= m
        below_top = np.where(occ[k], k + 1, below_top)
    out = list(items); added = 0.0
    from shapely.geometry import Polygon as _P
    for (b, k, c), m in fills.items():
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # cover raster/vector slop
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for cnt in cs:
            if len(cnt) >= 3:
                xy = cnt[:, 0, :].astype(float)
                pg = _P([(x * px, (Hh - 1 - y) * px) for x, y in xy]).buffer(px * 0.5)
                if not pg.is_empty:
                    polys.append(pg)
        if polys:
            from shapely.ops import unary_union as _uu
            g = _uu(polys)
            out.append((c, g, b * dz, k * dz, "floor"))
            added += g.area
    print(f"grounding: {len(fills)} floating spots filled from below, {added:.0f} mm^2")
    return out


def island_check(items, Wmm, Hmm, px=0.05, dz=0.2):
    """Fine (0.05 mm), layer-by-layer version of Bambu's floating-region test: islands of a layer that touch
    nothing in the layer below.  Returns [(z, area_mm2, (x_mm, y_mm))]."""
    W, Hh = int(np.ceil(Wmm / px)) + 2, int(np.ceil(Hmm / px)) + 2
    zmax = max(z1 for _, _, _, z1, _ in items)
    nz = int(np.ceil(zmax / dz)) + 1
    spans = [(int(round(z0 / dz)), int(round(z1 / dz)), g) for _, g, z0, z1, _ in items]
    prev, found = None, []
    for k in range(nz):
        cur = np.zeros((Hh, W), np.uint8)
        for k0, k1, g in spans:
            if k0 <= k < max(k0 + 1, k1):
                for q in Q.poly_list(g):
                    # each polygon on its own local canvas (its holes must not erase other items)
                    e = np.round(np.asarray(q.exterior.coords) / px).astype(np.int32); e[:, 1] = Hh - 1 - e[:, 1]
                    x0, y0 = max(0, e[:, 0].min()), max(0, e[:, 1].min())
                    x1, y1 = min(W, e[:, 0].max() + 1), min(Hh, e[:, 1].max() + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    loc = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.fillPoly(loc, [e - [x0, y0]], 1)
                    for r in q.interiors:
                        h = np.round(np.asarray(r.coords) / px).astype(np.int32); h[:, 1] = Hh - 1 - h[:, 1]
                        cv2.fillPoly(loc, [h - [x0, y0]], 0)
                    cur[y0:y1, x0:x1] |= loc
        if prev is not None and cur.any():
            nl, lab_, st_, cen_ = cv2.connectedComponentsWithStats(cur, connectivity=8)
            hit = np.zeros(nl, bool); hit[np.unique(lab_[(cur > 0) & (prev > 0)])] = True
            for i in range(1, nl):
                if not hit[i]:
                    found.append((round(k * dz, 1), st_[i, 4] * px * px, (round(cen_[i, 0] * px, 1), round((Hh - 1 - cen_[i, 1]) * px, 1))))
        prev = cur
    print(f"island check ({px} mm): {len(found)} floating islands, {sum(f[1] for f in found):.2f} mm^2" +
          (f"; e.g. {sorted(found, key=lambda f: -f[1])[:5]}" if found else ""))
    return found


def print_check(items, Wmm, Hmm, px=0.2, dz=0.2, overhang=0.45, out_png=None):
    """Printability from the build items: material at each height that has nothing under it (beyond ~one line of
    overhang), and how much of the strip layer is thinner than one 0.4 mm nozzle line can lay."""
    W, Hh = int(np.ceil(Wmm / px)) + 1, int(np.ceil(Hmm / px)) + 1
    zmax = max(z1 for _, _, _, z1, _ in items)
    nz = int(np.ceil(zmax / dz))
    occ = np.zeros((nz, Hh, W), bool)
    for _, g, z0, z1, _ in items:
        m = np.zeros((Hh, W), np.uint8)
        for q in Q.poly_list(g):
            ext = np.round(np.asarray(q.exterior.coords) / px).astype(np.int32)
            ext[:, 1] = Hh - 1 - ext[:, 1]
            cv2.fillPoly(m, [ext], 1)
            for r in q.interiors:
                hh = np.round(np.asarray(r.coords) / px).astype(np.int32); hh[:, 1] = Hh - 1 - hh[:, 1]
                cv2.fillPoly(m, [hh], 0)
        k0, k1 = int(round(z0 / dz)), int(round(z1 / dz))
        if k1 > k0:
            occ[k0:k1] |= m.astype(bool)
    rk = max(1, int(round(overhang / px)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rk + 1,) * 2)
    unsup = np.zeros((Hh, W), bool); per = []
    for k in range(1, nz):
        u = occ[k] & ~cv2.dilate(occ[k - 1].astype(np.uint8), ker).astype(bool)
        if u.any():
            per.append((u.sum() * px * px, round(k * dz, 1)))
            unsup |= u
    tot = sum(a for a, _ in per)
    # Bambu's "floating regions": an island of a layer that touches nothing in the layer below
    nfl, fl_area = 0, 0.0
    for k in range(1, nz):
        if not occ[k].any():
            continue
        nl, lab_ = cv2.connectedComponents(occ[k].astype(np.uint8), connectivity=8)
        if nl <= 1:
            continue
        hit = np.zeros(nl, bool); hit[np.unique(lab_[occ[k] & occ[k - 1]])] = True
        cnt = np.bincount(lab_.ravel(), minlength=nl)
        for i in range(1, nl):
            if not hit[i]:
                nfl += 1; fl_area += cnt[i] * px * px
    print(f"print check: floating islands {nfl} ({fl_area:.1f} mm^2)")
    top = occ[max(0, nz - 3)]
    op = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    thin = (top & ~op).sum() * px * px
    worst = max(per) if per else (0, 0)
    print(f"print check: unsupported {tot:.0f} mm^2 in total (worst {worst[0]:.0f} mm^2 at z={worst[1]} mm); "
          f"top strip layer {top.sum() * px * px:.0f} mm^2, pixels thinner than 0.4 mm: {thin:.0f} mm^2")
    if out_png is not None:
        vis = np.full((Hh, W, 3), 255, np.uint8); vis[occ.any(0)] = (200, 200, 200); vis[unsup] = (0, 0, 255)
        cv2.imwrite(out_png, vis)
    return tot


def layer_shift(items, LAY, C, a, H):
    """Raise every element by its scene layer (layer l: +l*layer_dz).  Risers under each raised region are
    coloured like the region's own surface, so the steps read as cliffs of the same paper."""
    from shapely.strtree import STRtree
    K = int(LAY.max()) + 1
    if a.smooth_mm > 0 and K > 1:
        # smooth the layer boundaries (one-hot blur + argmax keeps a clean partition, no pixel stairs)
        sig = a.smooth_mm / a.px
        stack = np.stack([cv2.GaussianBlur((LAY == l).astype(np.float32), (0, 0), sig) for l in range(K)])
        LAY = stack.argmax(0).astype(np.int32)
    off = [l * a.layer_dz for l in range(K)]
    regs = [mask_polys(LAY == l, a.px, H) for l in range(K)]
    out = []
    Hp, Wp = LAY.shape
    for c, g, z0, z1, kind in items:
        if kind == "base":
            out.append((c, g, z0, z1, kind))
            continue
        if g.area <= 20.0:   # small element: whole thing at the layer under its centre
            pt = g.representative_point()
            col_, row_ = int(np.clip(pt.x / a.px, 0, Wp - 1)), int(np.clip(H - 1 - pt.y / a.px, 0, Hp - 1))
            l = int(LAY[row_, col_])
            out.append((c, g, z0 + off[l], z1 + off[l], kind))
            continue
        for l in range(K):
            if regs[l].is_empty:
                continue
            gi = g.intersection(regs[l])
            if not gi.is_empty and gi.area > 0.01:
                out.append((c, gi, z0 + off[l], z1 + off[l], kind))
    # risers: slab (base_h + off[l-1], base_h + off[l]) under every pixel with layer >= l, in that pixel's colour
    C = C.copy()
    hole = C < 0
    if hole.any() and (~hole).any():
        _, idx = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(idx.max() + 1, np.int64); lut[idx[~hole]] = C[~hole]
        C[hole] = lut[idx[hole]]
    for l in range(1, K):
        for c in np.unique(C[(LAY >= l) & (C >= 0)]):
            m = (LAY >= l) & (C == c)
            if m.sum() < 4:
                continue
            g = mask_polys(m, a.px, H)
            if not g.is_empty:
                out.append((int(c), g, a.base_h + off[l - 1], a.base_h + off[l], "floor"))
    print(f"layer shift: {K} layers, dz {a.layer_dz} mm")
    return out


def resolve(items):
    """Group by (colour, z0, z1), then remove overlaps between groups whose z ranges overlap.
    Floors win over strips; among strips the taller wins."""
    groups = {}
    for c, g, z0, z1, kind in items:
        key = (c, round(z0, 3), round(z1, 3), "solid" if kind in ("base", "floor") else "strip")
        groups.setdefault(key, []).append(g)
    G = [(k, unary_union(v).buffer(0)) for k, v in groups.items()]
    G.sort(key=lambda t: (0 if t[0][3] == "solid" else 1, -t[0][2]))
    done = []
    out = []
    for k, g in G:
        c, z0, z1, _ = k
        for (k2, g2) in done:
            if z0 < k2[2] - 1e-6 and k2[1] < z1 - 1e-6 and g.intersects(g2):
                g = g.difference(g2)
        g = g.buffer(0)
        if not g.is_empty and g.area > 0.01:
            done.append((k, g))
            out.append((c, g, z0, z1))
    return out


def preview_items(path, items, cols, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    def patch(p, fc, ec="none", lw=0, z=1):
        verts, codes = [], []
        for ring in [p.exterior] + list(p.interiors):
            cc = np.asarray(ring.coords)
            verts += cc.tolist(); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(cc) - 2) + [MPath.CLOSEPOLY]
        return PathPatch(MPath(verts, codes), fc=fc, ec=ec, lw=lw, zorder=z)

    b = unary_union([g for _, g, _, _ in items]).bounds
    zmax = max(z1 for *_, z1 in items)
    fig, ax = plt.subplots(figsize=(10, 10 * (b[3] - b[1]) / max(b[2] - b[0], 1)), dpi=170)
    for c, g, z0, z1 in sorted(items, key=lambda t: t[3]):
        rgb = Q.hex2rgb(cols[c]) / 255
        f = z1 / zmax
        fc = tuple(np.clip(rgb * (0.7 + 0.3 * f) + 0.15 * f * (1 - rgb), 0, 1))
        off = 0.06 * (z1 - z0) + 0.05
        for p in Q.poly_list(g):
            ax.add_patch(patch(affinity.translate(p, off, -off), (0, 0, 0, 0.3), z=2 * z1 - 0.01))
            ax.add_patch(patch(p, fc, ec=tuple(np.minimum(1, rgb * 0.5 + 0.5)), lw=0.15, z=2 * z1))
    ax.set_xlim(b[0], b[2]); ax.set_ylim(b[1], b[3]); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8)
    fig.savefig(path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("out")
    ap.add_argument("--width", type=float, default=180)
    ap.add_argument("--px", type=float, default=0.2)
    ap.add_argument("--colors", default="auto", help="1-16 filaments (>4 needs more than one AMS), or auto = as many distinct colours as the image has")
    ap.add_argument("--palette", default="")
    ap.add_argument("--layer-order", default="", help="back->front, colour indices (1,3,4,2) or colours matched to the "
                    "palette ('#e4c8d5,#8b706d,black,pink'); default: big-part colours at the back")
    ap.add_argument("--base-h", type=float, default=0.4)
    ap.add_argument("--deck", type=float, default=0.6, help="floor rise per depth layer mm")
    ap.add_argument("--amodal", type=float, default=2.0, help="back layers continue this far under front layers mm")
    ap.add_argument("--wall", type=float, default=0.5)
    ap.add_argument("--pitch", type=float, default=1.2)
    ap.add_argument("--clear", type=float, default=0.25)
    ap.add_argument("--min-part", type=float, default=0.8, help="parts whose inset area is below this mm^2 get only a floor")
    ap.add_argument("--small-part", type=float, default=90.0, help="parts below this mm^2 get a shaped coil, larger get flow strips")
    ap.add_argument("--mix", type=int, default=1, help="flow strips take the photo colour under them")
    ap.add_argument("--h-min", type=float, default=1.6)
    ap.add_argument("--h-max", type=float, default=6.0)
    ap.add_argument("--h-lum", type=float, default=0.4)
    ap.add_argument("--h-jitter", type=float, default=0.07)
    ap.add_argument("--h-dome", type=float, default=1.2)
    ap.add_argument("--h-step", type=float, default=0.4)
    ap.add_argument("--flow-sep", type=float, default=2.4)
    ap.add_argument("--flow-test", type=float, default=0.55)
    ap.add_argument("--flow-boundary", type=float, default=0.3)
    ap.add_argument("--flow-min-len", type=float, default=6.0)
    ap.add_argument("--flow-max-len", type=float, default=80.0)
    ap.add_argument("--curl-prob", type=float, default=0.8)
    ap.add_argument("--curl-min-r", type=float, default=1.2)
    ap.add_argument("--curl-max", type=float, default=3.0)
    ap.add_argument("--curl-min-len", type=float, default=6.0)
    ap.add_argument("--sam-points", type=int, default=48)
    ap.add_argument("--sam-crops", type=int, default=2, help="SAM crop layers: 2 = also zoomed 2x2/4x4 crops -> individual small shapes")
    ap.add_argument("--segmenter", default="auto", choices=["auto", "sam", "sam2", "vector", "fz", "vit", "npz"])
    ap.add_argument("--parts-npz", default="", help="decomposition from layers3d.py (P, LAY)")
    ap.add_argument("--layer-dz", type=float, default=0.6, help="extra height per scene layer (mm), npz segmenter")
    ap.add_argument("--print-palette", default="basic", help="filament colours used to PRINT the photo's clusters: "
                    "'basic' (white, black, yellow, red, ...; closest match), comma hex/names, or '' = the photo's own colours")
    ap.add_argument("--add-vit-flowers", default="", help="vit_*.npz cache: add its small flowers where none were fitted")
    ap.add_argument("--vit-flower-rmax", type=float, default=2.5, help="mm; only ViT flowers smaller than this are added")
    ap.add_argument("--smooth-px", type=int, default=2, help="npz segmenter: median-smooth part edges")
    ap.add_argument("--dots-min", type=float, default=0.0, help="pink cluster parts above this mm^2 -> background floor + blossom dots (0 off)")
    ap.add_argument("--dot-r", type=float, nargs=2, default=[0.7, 1.4])
    ap.add_argument("--scene-outline", type=int, default=1, help="contrast outlines between layers3d scene parts")
    ap.add_argument("--black-max-mm", type=float, default=0.0, help="black only for parts thinner than this (0 = off)")
    ap.add_argument("--vit-ckpt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/quillvit/last.pt"))
    ap.add_argument("--vit-scale", type=float, default=2.0, help="image upscale before the ViT (flowers ~5-30 px radius)")
    ap.add_argument("--blossoms", type=int, default=0, help="0 off, 1 = LoG centres + SAM point prompt per flower, "
                    "2 = SAM's own round flower-sized pink shapes (best loss)")
    ap.add_argument("--blossom-area", type=float, nargs=2, default=[2.0, 400.0], help="mm^2 range of a blossom shape")
    ap.add_argument("--blossom-round", type=float, default=0.3, help="min minor/major variance ratio")
    ap.add_argument("--flowers", type=int, default=1, help="build blossoms as 5 petals + centre with contrast outline")
    ap.add_argument("--petal-min-r", type=float, default=1.6, help="blossoms smaller than this radius mm: outline + centre only")
    ap.add_argument("--post-max", type=float, default=1.5, help="parts below this area mm^2 become solid posts (not dropped)")
    ap.add_argument("--dividers", type=int, default=1, help="black divider strip around the big back-colour regions (sky, river)")
    ap.add_argument("--divider-area", type=float, default=150.0)
    ap.add_argument("--divider-color", default="brown", choices=["brown", "pink"], help="never black (no black on white)")
    ap.add_argument("--flower-outline", default="pale", choices=["pale", "same"])
    ap.add_argument("--flower-fit", type=int, default=0, help="exact 5-petal blossoms: 0 off, 1 LoG centres, "
                    "2 cover each blossom shape with stacked fitted flowers")
    ap.add_argument("--max-stack", type=int, default=4, help="max flowers stacked on one blossom shape")
    ap.add_argument("--stack-dz", type=float, default=0.4, help="each stacked flower sits this much higher mm")
    ap.add_argument("--blossom-a", type=float, default=5.0, help="min Lab a* (pinkness) of a blossom shape")
    ap.add_argument("--sam3", type=int, default=0, help="blossom shapes = SAM 3 instances of --sam3-prompt (gated checkpoint)")
    ap.add_argument("--sam3-prompt", default="flower")
    ap.add_argument("--fit-up", type=int, default=3)
    ap.add_argument("--fit-min-score", type=float, default=0.35)
    ap.add_argument("--fit-overlap", type=float, default=0.35)
    ap.add_argument("--fit-size-bonus", type=float, default=0.06)
    ap.add_argument("--eval-only", action="store_true", help="stop after the loss (fast parameter search)")
    ap.add_argument("--dark-black", type=int, default=1, help="black is one filament; the other colours cluster from non-dark shapes")
    ap.add_argument("--black-L", type=float, default=28.0, help="shapes darker than this (Lab L) are not used for the colour clusters")
    ap.add_argument("--cache-dir", default="", help="where segmentation caches go (default out dir)")
    ap.add_argument("--sam-crop-down", type=int, default=1, help="1 = same point density in zoomed crops (finds single blossoms)")
    ap.add_argument("--sam-iou", type=float, default=0.75)
    ap.add_argument("--sam-stab", type=float, default=0.85)
    ap.add_argument("--color-mode", default="shape", choices=["shape", "pixel"], help="shape: palette from shape mean colours")
    ap.add_argument("--thin-mm", type=float, default=2.2, help="shapes thinner than this become one centre-line scroll strip")
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--layer-h", type=float, default=0.2)
    ap.add_argument("--slice", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smooth-mm", type=float, default=0.8, help="Gaussian smoothing (mm) of strip paths and outlines; 0 = off")
    ap.add_argument("--ink", type=int, default=-1, help="line art: dark lines -> one solid shape (-1 auto = on when the darkest filament is black and, with 3+ colours, the bottom stroke is thin (line art), 0 off, 1 on)")
    ap.add_argument("--ink-auto-max-mm", type=float, default=3.0, help="auto ink: thicker measured bottom stroke = not line art")
    ap.add_argument("--ink-gap-mm", type=float, default=1.0, help="ink: close gaps narrower than this (attach strokes)")
    ap.add_argument("--ink-fill-mm2", type=float, default=8.0, help="ink: paper pockets enclosed by ink smaller than this become ink")
    ap.add_argument("--ink-bottom", type=float, default=0.2, help="ink: min stroke width measured in this bottom fraction of the drawing")
    ap.add_argument("--dense", type=int, default=1, help="main object(s) get dense quilling (packed coils + close scrolls)")
    ap.add_argument("--dense-band", type=float, default=6.0, help="dense: width of the flowing bands the region is cut into mm")
    ap.add_argument("--dense-cell", type=float, nargs=2, default=[6.0, 10.0], help="dense: cell width (across the flow; length = --dense-stretch x width) range range along a band mm")
    ap.add_argument("--obj-outline", type=int, default=1, help="solid outline (darkest filament) around the main object(s); 0 off")
    ap.add_argument("--npz-color-own", type=float, default=20.0, help="layers3d input: parts take their object's colour unless they differ by more than this (Lab, L half weight; 0 = per part)")
    ap.add_argument("--color-refine-mm2", type=float, default=0.0, help="same-colour areas this big inside a part of another colour keep their own colour (0 = off)")
    ap.add_argument("--island-light-mm2", type=float, default=150.0, help="same for the lightest colour (white patches inside the object)")
    ap.add_argument("--island-mm2", type=float, default=50.0, help="colour islands smaller than this inside the object take the surrounding colour (0 = off)")
    ap.add_argument("--ink-detail-max-share", type=float, default=0.06, help="more detail than this share of the object = texture, no detail ink")
    ap.add_argument("--black-chroma", type=float, default=15.0, help="dark areas more colourful than this (Lab chroma) are not printed black")
    ap.add_argument("--ink-detail-w-mm", type=float, default=1.0, help="printed width of laces/seams")
    ap.add_argument("--ink-detail-smooth-mm", type=float, default=0.35, help="edge smoothing of laces/seams")
    ap.add_argument("--ink-join-mm", type=float, default=0.8, help="shaded pictures: bridge line gaps narrower than this (0 = off)")
    ap.add_argument("--ink-crumb-mm2", type=float, default=3.0, help="shaded pictures: drop loose line bits smaller than this")
    ap.add_argument("--part-outline-mm", type=float, default=1.2, help="solid dark line between colour areas inside the object (0 = off)")
    ap.add_argument("--part-outline-objects", type=int, default=1, help="also outline where two layers3d objects of one colour meet")
    ap.add_argument("--part-outline-sub-mm2", type=float, default=150.0, help="also outline between segmentation parts at least this big (0 = off)")
    ap.add_argument("--part-outline-smooth-mm", type=float, default=0.8, help="colour-map clean-up before part outlines")
    ap.add_argument("--part-outline-min-mm2", type=float, default=20.0, help="colour areas smaller than this draw no outline")
    ap.add_argument("--part-outline-min-len-mm", type=float, default=4.0, help="drop outline pieces shorter than this")
    ap.add_argument("--ink-detail-mm", type=float, default=3.0, help="thin dark details (laces, seams) narrower than this become ink (0 = off)")
    ap.add_argument("--ink-detail-dL", type=float, default=14.0, help="how much darker than the surroundings a detail must be (L*)")
    ap.add_argument("--ink-detail-len-mm", type=float, default=5.0, help="minimum stroke length of a detail")
    ap.add_argument("--strip-gap", type=float, default=0.2, help="min gap between same-colour strips so the slicer keeps them as separate continuous lines (0 = off)")
    ap.add_argument("--mesh-union", type=int, default=1, help="one merged manifold solid per colour (no slicer mesh-error warnings)")
    ap.add_argument("--ground", type=int, default=1, help="fill under any floating material (no floating regions)")
    ap.add_argument("--ams", default="", help='filament colours in AMS slot order, e.g. "#000000,#4f3f24,#00ae42,#ffffff"')
    ap.add_argument("--ams-type", default="", help='filament kind per slot (pla, wood), e.g. "pla,wood,pla,pla"')
    ap.add_argument("--backing", default="full", choices=["full", "silhouette"], help="silhouette: no backing plate outside the subject")
    ap.add_argument("--backing-color", default="outline", choices=["outline", "back"], help="silhouette backing plate colour: the outline colour (default) or the back colour")
    ap.add_argument("--backing-join-mm", type=float, default=2.0, help="silhouette: close gaps narrower than this so it prints as one piece")
    ap.add_argument("--backing-min-mm2", type=float, default=20.0, help="silhouette: drop loose pieces smaller than this")
    ap.add_argument("--region-color", default="", help='"mask.png=colour:dark|light|all;..." recolour inside a mask (input image size)')
    ap.add_argument("--region-crumb-mm2", type=float, default=15.0, help="after --region-color: colour crumbs smaller than this merge into their surroundings")
    ap.add_argument("--recolor", default="", help='hand touch-ups "x,y,r=colour;..." in mm from bottom-left: non-black pixels in the disc')
    ap.add_argument("--thing-colors", default="", help='force prompted things to a filament, e.g. "sand=brown,mount fuji=white"')
    ap.add_argument("--obj-min-mm2", type=float, default=30.0, help="drop object pieces smaller than this")
    ap.add_argument("--obj-bg-color-only", type=int, default=1, help="border layer = background only where it has the border colour")
    ap.add_argument("--obj-bg-min-mm2", type=float, default=100.0, help="other-coloured areas of the border layer at least this big join the object")
    ap.add_argument("--obj-outline-in", type=float, default=0.2, help="share of the object outline inside the object edge (rest outside)")
    ap.add_argument("--obj-outline-mm", type=float, default=1.6, help="object outline width mm")
    ap.add_argument("--dense-stretch", type=float, default=1.3, help="dense: cells are this many times longer along the flow")
    ap.add_argument("--dense-fill", default="swirl", choices=["swirl", "mix"], help="dense cells: swirl = every cell one strip "
                    "spiralling to its centre in its own shape; mix = coils / nested rings / ribbed / double coils")
    ap.add_argument("--dense-wall", type=float, default=0.42, help="dense swirl strip width mm (0 = --wall); 0.42 = one 0.4 nozzle line")
    ap.add_argument("--bg-major", type=float, default=0.6, help="solid background: a colour covering more than this share of "
                    "the background is kept as the backdrop colour (else the lightest colour)")
    ap.add_argument("--background", default="solid", choices=["solid", "quill"], help="solid: plain flat background in the "
                    "lightest colour (white), no strips; quill: flowing strips as before")
    ap.add_argument("--swirl-offset-fallback", type=int, default=1, help="cells the radial swirl cannot wind cleanly get an offset spiral (not a centre line)")
    ap.add_argument("--turn-gap", type=float, default=0.12, help="swirl turns closer than this get rebuilt (slicer would fuse them) (0 = off)")
    ap.add_argument("--dense-clear", type=float, default=0.15, help="gap between swirl turns / swirl and wall mm (with --dense-pitch 0: pitch = dense-wall + this)")
    ap.add_argument("--dense-ring-wall", type=float, default=0.42, help="cell wall width mm (0 = --wall)")
    ap.add_argument("--dense-gap", type=float, default=0.0, help="extra gap between neighbouring cell walls mm (the 1 px cell border is always there)")
    ap.add_argument("--swirl-alpha", type=float, default=0.4, help="swirl shape keeping: 1 = turns are scaled copies (wider "
                    "gaps along long axes), 0 = even offsets (densest, turns go rounder/thinner)")
    ap.add_argument("--swirl-tip", type=float, default=2.0, help="teardrop: max tip/core distance ratio (lower = tighter fan)")
    ap.add_argument("--swirl-teardrop", type=float, default=0.3, help="share of swirls with the core moved to the round end (teardrop/marquise)")
    ap.add_argument("--swirl-shift", type=float, nargs=2, default=[0.3, 0.75], help="teardrop core shift range (share of the cell's half-length)")
    ap.add_argument("--swirl-core", type=float, default=0.4, help="swirl core radius mm (open hole when --swirl-hole 1)")
    ap.add_argument("--swirl-loose", type=float, default=1.0, help="outer turns this many times looser than the core (released paper coil)")
    ap.add_argument("--swirl-hole", type=int, default=0, help="swirls end in a small open core (quilling tool hole) instead of a curl")
    ap.add_argument("--dense-h", type=float, default=4.5, help="all dense shapes the same strip height mm (paper strips are one width); 0 = varied")
    ap.add_argument("--dense-small", type=float, default=0.35, help="share of cells that are small round coils between the big shapes")
    ap.add_argument("--swirl-round", type=float, default=10.0, help="swirl outer turn angular smoothing (deg): rounder corners")
    ap.add_argument("--swirl-round-inner", type=float, default=30.0, help="swirl inner turns blend to this smoothing (deg): round curls")
    ap.add_argument("--dense-ring-smooth", type=float, default=0.7, help="cell wall outline smoothing sigma mm")
    ap.add_argument("--dense-round", type=float, default=0.3, help="dense: corner rounding of the cells mm")
    ap.add_argument("--dense-min-len", type=float, default=1.5, help="dense: shortest gap scroll mm")
    ap.add_argument("--dense-rmin", type=float, default=0.8, help="dense: smallest coil radius mm")
    ap.add_argument("--dense-rmax", type=float, default=3.0, help="dense: largest coil radius mm")
    ap.add_argument("--dense-pitch", type=float, default=0.0, help="dense: coil winding pitch mm (tight)")
    ap.add_argument("--dense-sep", type=float, default=1.0, help="dense: scroll spacing in the gaps mm")
    ap.add_argument("--ink-merge", type=int, default=1, help="ink: merge touching parts of the same print colour")
    ap.add_argument("--ink-min-mm", type=float, default=0.8, help="ink: absolute floor on the stroke width")
    a = ap.parse_args()
    if a.segmenter == "auto":
        a.segmenter = "npz" if a.parts_npz else "sam"
    if a.colors == "auto" and not a.palette:
        img_ = cv2.imread(a.image)
        a.colors = Q.count_colors(to_lab(cv2.resize(img_, None, fx=min(1, 600 / max(img_.shape[:2])), fy=min(1, 600 / max(img_.shape[:2])), interpolation=cv2.INTER_AREA)))
        print("auto colours:", a.colors)
    a.colors = int(a.colors) if a.colors != "auto" else 4
    if not 1 <= a.colors <= 16 and not a.palette:
        sys.exit("1-16 filaments")
    if a.colors > 4:
        print(f"note: {a.colors} filaments > 4 AMS slots: needs a second AMS (or manual swaps)")
    os.makedirs(a.out, exist_ok=True)

    items, cols, order, top, counts, (Wmm, Hmm), P, C = build(a)
    if os.environ.get('QDUMP'):
        import pickle; pickle.dump((items, cols), open(os.environ['QDUMP'], 'wb'))
    if a.strip_gap > 0:
        items = separate_strips(items, a.strip_gap)
    if a.ground:
        items = ground_items(items, Wmm, Hmm)
    island_check(items, Wmm, Hmm)
    print_check(items, Wmm, Hmm, overhang=0.0, out_png=os.path.join(a.out, 'unsupported.png'))
    # part map preview
    rng = np.random.default_rng(1)
    pv = rng.integers(40, 255, (P.max() + 1, 3)).astype(np.uint8)[P]
    cv2.imwrite(os.path.join(a.out, "parts.png"), pv)
    seg = np.zeros(C.shape + (3,), np.uint8)
    for i, c in enumerate(cols):
        seg[C == i] = Q.hex2rgb(c)[::-1]
    cv2.imwrite(os.path.join(a.out, "segmentation.png"), seg)

    R = resolve(items)
    zmax = max(z1 for *_, z1 in R)
    from loss import render_topview, image_loss
    src = cv2.resize(cv2.imread(a.image), (C.shape[1], C.shape[0]), interpolation=cv2.INTER_AREA)
    rend = render_topview(R, cols, C.shape[1], C.shape[0], a.px)
    L = image_loss(rend, src, a.px)
    # depth map of the design for the side-by-side
    zimg = np.zeros(C.shape, np.float32)
    for c_, g_, z0_, z1_ in sorted(R, key=lambda t: t[3]):
        for p_ in Q.poly_list(g_):
            mm = np.zeros(C.shape, np.uint8)
            cv2.fillPoly(mm, [np.round(np.stack([np.asarray(p_.exterior.coords)[:, 0] / a.px, C.shape[0] - np.asarray(p_.exterior.coords)[:, 1] / a.px], 1)).astype(np.int32)], 1)
            zimg[mm > 0] = z1_
    zv = cv2.applyColorMap((255 * zimg / max(zmax, 1e-6)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(os.path.join(a.out, "compare.png"), np.hstack([src, rend, zv]))
    print("loss:", L)
    json.dump(dict(loss=L, args=vars(a)), open(os.path.join(a.out, "loss.json"), "w"), indent=1)
    if a.eval_only:
        return
    preview_items(os.path.join(a.out, "preview.png"), R, cols,
                  f"{sum(counts.values())} strips " + " ".join(f"{k}:{v}" for k, v in counts.items())
                  + f"  layers back->front {[cols[c] for c in order]}  max z {zmax:.1f} mm")

    import trimesh
    parts, names, hexes = [], [], []
    for c in order:
        if a.mesh_union:
            um = Q.extrude_union([(g, z0, z1) for cc, g, z0, z1 in R if cc == c])
            ms = [um] if um is not None else []
        else:
            ms = [Q.extrude(g, z0, z1) for cc, g, z0, z1 in R if cc == c]
            ms = [m for m in ms if m is not None]
        if ms:
            parts.append(trimesh.util.concatenate(ms)); names.append(f"layer{order.index(c) + 1}_{cols[c][1:]}"); hexes.append(cols[c])
    for m, nme in zip(parts, names):
        m.export(os.path.join(a.out, f"{nme}.stl"))
    ext = list(range(1, len(parts) + 1))
    kinds = None
    if a.ams:
        # AMS order: slot i holds that filament; each colour part goes to the nearest slot colour
        ams_ = [Q.palette_spec(h)[0] for h in a.ams.split(",")]
        al_ = np.array([Q.hex2lab(h) for h in ams_])
        ext = [int(np.argmin(np.linalg.norm(al_ - Q.hex2lab(h), axis=1))) + 1 for h in hexes]
        hexes = ams_
        kinds = [k.strip().lower() for k in a.ams_type.split(",")] if a.ams_type else ["pla"] * len(ams_)
        print("AMS slots:", [f"{i + 1}:{h}:{k}" for i, (h, k) in enumerate(zip(ams_, kinds))], "parts ->", dict(zip(names, ext)))
    allv = np.vstack([p.vertices for p in parts]); span = allv.max(0) - allv.min(0)
    if span[0] > 256 or span[1] > 256:
        print(f"WARNING: {span[0]:.0f} x {span[1]:.0f} mm exceeds the 256 mm bed")
    tmf = os.path.join(a.out, "quilling.3mf")
    Q.write_bambu_3mf(tmf, parts, names, ext, project_settings=Q.project_settings(hexes, a.layer_h, kinds) if os.path.exists(Q.BAMBU) else None)
    info = dict(size_mm=[round(float(v), 1) for v in span], filaments=[dict(slot=e, part=nm, color=hexes[e - 1], kind=(kinds[e - 1] if kinds else "pla")) for e, nm in zip(ext, names)],
                floor_tops=[round(top[c], 2) for c in order], elements=counts, loss=L, args=vars(a))
    # for blender_scene.py compatibility
    info["filaments_stl"] = [nm + ".stl" for nm in names]
    if a.slice:
        rc, r = Q.slice_bambu(tmf, os.path.join(a.out, "slice"), len(hexes), hexes, a.layer_h, kinds)
        info["slice"] = dict(rc=rc, result=r.get("error_string"))
        gdir = os.path.join(a.out, "slice")
        gc = [f for f in os.listdir(gdir) if f.endswith(".gcode")]
        if gc:
            for line in open(os.path.join(gdir, gc[0]), errors="ignore"):
                if line.startswith(("; total filament weight", "; model printing time", "; total layer number")):
                    info["slice"][line[2:].split(":")[0].split("[")[0].strip()] = line.split(":", 1)[1].strip()
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
