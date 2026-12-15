#!/usr/bin/env python3
"""Plot extrusion moves of one layer from a Bambu gcode, coloured by active filament; report tool changes."""
import re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

g, out, z_want = sys.argv[1], sys.argv[2], float(sys.argv[3])
cols = None
tool, x, y, z, e_abs = 0, 0.0, 0.0, 0.0, True
segs = {}
changes = 0
for line in open(g, errors="ignore"):
    if line.startswith("; filament_colour ="):
        cols = [c.strip() for c in line.split("=", 1)[1].split(";")]
    if line.startswith("M620 S") and "A" in line:
        m = re.match(r"M620 S(\d+)A", line)
        if m and int(m.group(1)) != 255: tool = int(m.group(1)); changes += 1
    if line.startswith("; FEATURE:"):
        feat = line.split(":", 1)[1].strip()
    if line.startswith(("G1", "G0", "G2", "G3")):
        p = dict(re.findall(r"([XYZEF])(-?[\d.]+)", line))
        nx, ny = float(p.get("X", x)), float(p.get("Y", y))
        if "Z" in p: z = float(p["Z"])
        if line.startswith("G1") and float(p.get("E", 0)) > 0 and abs(z - z_want) < 0.05 and feat not in ("Prime tower",):
            segs.setdefault(tool, []).append([(x, y), (nx, ny)])
        x, y = nx, ny
fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
for t, S in segs.items():
    ax.add_collection(LineCollection(S, colors=cols[t] if cols else None, linewidths=0.4))
allp = np.array([p for S in segs.values() for s in S for p in s])
ax.set_xlim(allp[:, 0].min() - 2, allp[:, 0].max() + 2); ax.set_ylim(allp[:, 1].min() - 2, allp[:, 1].max() + 2)
ax.set_aspect("equal"); ax.set_facecolor("#888"); ax.set_title(f"z={z_want}  segments per filament: " + str({t: len(S) for t, S in segs.items()}))
fig.savefig(out, bbox_inches="tight")
print("filament changes (M620):", changes, " segments at z:", {t: len(S) for t, S in segs.items()})
