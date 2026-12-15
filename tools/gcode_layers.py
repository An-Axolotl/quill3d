"""Render a Bambu G-code file layer by layer, like the slicer's preview slider.

    python tools/gcode_layers.py plate_1.gcode frames/ --every 1 --width 720 --elev 60

Writes frames/layer_###.png (the print up to and including that layer, oblique view from the front).
Extrusions are drawn in their filament colour (from the G-code header), with a darker side face so
strip walls read as walls. Arcs (G2/G3) are interpolated; the prime tower and travel moves are skipped.
"""
import argparse
import math
import os
import re

import cv2
import numpy as np

NUM = re.compile(r"([XYZEIJ])(-?\d*\.?\d+)")


def parse(path):
    """-> list of layers; each layer = (z, h, {tool: [(x0, y0, x1, y1), ...]})."""
    cols, layers = None, []
    t, x, y, z, h, feat = 0, 0.0, 0.0, 0.0, 0.2, ""
    cur = None
    for line in open(path, errors="ignore"):
        if line[0] == ";":
            if line.startswith("; filament_colour =") and cols is None:
                cols = [c.strip() for c in line.split("=", 1)[1].split(";")]
            elif line.startswith("; Z_HEIGHT:"):
                z = float(line.split(":")[1]); cur = {}; layers.append((z, h, cur))
            elif line.startswith("; LAYER_HEIGHT:"):
                h = float(line.split(":")[1])
                if layers:
                    layers[-1] = (layers[-1][0], h, layers[-1][2])
            elif line.startswith("; FEATURE:"):
                feat = line.split(":", 1)[1].strip()
            continue
        if line[0] == "T" and line[1:].strip().isdigit():
            t = int(line[1:]); continue
        c = line[:3]
        if c not in ("G1 ", "G0 ", "G2 ", "G3 "):
            continue
        m = dict(NUM.findall(line.split(";", 1)[0]))
        nx, ny = float(m.get("X", x)), float(m.get("Y", y))
        ext = cur is not None and float(m.get("E", 0)) > 0 and feat not in ("Prime tower", "Custom") and c != "G0 "
        if ext:
            segs = cur.setdefault(t, [])
            if c in ("G2 ", "G3 ") and ("I" in m or "J" in m):
                cx, cy = x + float(m.get("I", 0)), y + float(m.get("J", 0))
                a0, a1 = math.atan2(y - cy, x - cx), math.atan2(ny - cy, nx - cx)
                r = math.hypot(x - cx, y - cy)
                if c == "G2 " and a1 >= a0: a1 -= 2 * math.pi
                if c == "G3 " and a1 <= a0: a1 += 2 * math.pi
                k = max(2, int(abs(a1 - a0) * r / 0.3))
                aa = np.linspace(a0, a1, k + 1)
                px_, py_ = cx + r * np.cos(aa), cy + r * np.sin(aa)
                segs.extend(zip(px_[:-1], py_[:-1], px_[1:], py_[1:]))
            else:
                segs.append((x, y, nx, ny))
        x, y = nx, ny
    return cols or [], layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gcode"); ap.add_argument("out")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--elev", type=float, default=60, help="view elevation (deg), 90 = top view")
    ap.add_argument("--every", type=int, default=1, help="write a frame every N layers")
    ap.add_argument("--zscale", type=float, default=1.5, help="exaggerate heights for readability")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols, layers = parse(a.gcode)
    rgb = [tuple(int(c[i:i + 2], 16) for i in (5, 3, 1)) for c in cols]  # BGR
    allp = np.array([s for _, _, d in layers for v in d.values() for s in v])
    # model bounds; percentiles ignore the few purge/wipe blobs the printer leaves off the model
    x0, x1 = np.percentile(allp[:, [0, 2]], [0.05, 99.95]) + [-2, 2]
    y0, y1 = np.percentile(allp[:, [1, 3]], [0.05, 99.95]) + [-2, 2]
    zmax = layers[-1][0]
    se, ce = math.sin(math.radians(a.elev)), math.cos(math.radians(a.elev))
    m = 12
    s = (a.width - 2 * m) / (x1 - x0)
    H = int((y1 - y0) * se * s + zmax * a.zscale * ce * s + 2 * m)
    img = np.full((H, a.width, 3), (58, 58, 58), np.uint8)
    lw = max(1, int(round(0.45 * s)))

    def proj(X, Y, Z):
        return (np.stack([m + (X - x0) * s, H - m - ((Y - y0) * se + Z * a.zscale * ce) * s], -1) * 16).astype(np.int32)

    for li, (z, h, d) in enumerate(layers):
        for t, segs in d.items():
            S = np.asarray(segs)
            S = S[(S[:, [0, 2]].min(1) >= x0) & (S[:, [0, 2]].max(1) <= x1) & (S[:, [1, 3]].min(1) >= y0) & (S[:, [1, 3]].max(1) <= y1)]
            col = np.array(rgb[t] if t < len(rgb) else (200, 200, 200), float)
            lit = 0.72 + 0.28 * z / zmax  # higher = lighter, like the slicer's height shading
            side = tuple(int(v) for v in np.clip(col * 0.55 * lit + 10, 0, 255))
            top = tuple(int(v) for v in np.clip(col * lit + 18, 0, 255))
            for zz, cc in ((z - h, side), (z, top)):
                p0, p1 = proj(S[:, 0], S[:, 1], zz), proj(S[:, 2], S[:, 3], zz)
                for q0, q1 in zip(p0, p1):
                    cv2.line(img, tuple(q0), tuple(q1), cc, lw, cv2.LINE_AA, shift=4)
        if (li + 1) % a.every == 0 or li == len(layers) - 1:
            cv2.imwrite(os.path.join(a.out, f"layer_{li + 1:03d}.png"), img)
    print(f"{len(layers)} layers, {len(cols)} filaments -> {a.out}")


if __name__ == "__main__":
    main()
