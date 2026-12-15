"""Cut the subject out of a photo with SAM 3 text prompts and place it on white.

    .venv/bin/python extract_fg.py photo.jpg photo_fg.png \
        --keep "bonsai tree,bonsai pot,round tray,white gravel" --hull "bonsai pot" --pad 40

--keep  prompts whose masks are kept (union of all instances)
--hull  prompts replaced by their convex hull (a pot rim -> rim + soil + stones)
--pad   white border in pixels (room for the outline strip)
Writes the composite, plus <out>_mask.png. Needs the gated facebook/sam3 checkpoint (see README).
"""
import argparse
import os

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.morphology import convex_hull_image, remove_small_objects

from layers3d import sam3_instances


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("out")
    ap.add_argument("--keep", required=True)
    ap.add_argument("--hull", default="")
    ap.add_argument("--pad", type=int, default=0)
    ap.add_argument("--min-px", type=int, default=2000, help="drop kept specks smaller than this")
    ap.add_argument("--feather", type=float, default=1.2, help="alpha blur sigma (px)")
    ap.add_argument("--cache-dir", default="work/l3cache")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    keep = [p.strip() for p in a.keep.split(",") if p.strip()]
    hull = {p.strip() for p in a.hull.split(",") if p.strip()}
    os.makedirs(a.cache_dir, exist_ok=True)
    fg = np.zeros(img.shape[:2], bool)
    for e in sam3_instances(img, keep, a.cache_dir, thr=0.4):
        fg |= convex_hull_image(e["mask"]) if e["label"] in hull else e["mask"]
    fg = binary_fill_holes(fg)
    fg = remove_small_objects(fg, a.min_px)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    al = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), a.feather)[..., None]
    out = (img * al + 255 * (1 - al)).astype(np.uint8)
    m = (fg * 255).astype(np.uint8)
    if a.pad:
        out = cv2.copyMakeBorder(out, *[a.pad] * 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        m = cv2.copyMakeBorder(m, *[a.pad] * 4, cv2.BORDER_CONSTANT, value=0)
    cv2.imwrite(a.out, out)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_mask.png", m)
    print(f"kept {fg.mean():.1%} of the image -> {a.out}")


if __name__ == "__main__":
    main()
