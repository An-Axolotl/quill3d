"""Image-fidelity loss of a quilling design vs the source photo.

render_topview(items, cols, W, H, px): what you see from above (tallest surface wins), RGB uint8 (H, W, 3)
image_loss(render_bgr, src_bgr, px):  dict(color=mean dE76 @1 mm blur, structure=1-SSIM(L), edge=1-F1 of edges, total)
"""
import numpy as np
import cv2


def render_topview(items, cols, W, H, px):
    """items: (colour, shapely geom, z0, z1). Rasterised in mm frame (y up) at px mm/pixel."""
    from quill import hex2rgb, poly_list
    img = np.full((H, W, 3), 255, np.uint8)
    for c, g, z0, z1 in sorted(items, key=lambda t: t[3]):
        bgr = tuple(int(v) for v in hex2rgb(cols[c])[::-1])
        for p in poly_list(g):
            rings = [np.asarray(p.exterior.coords)] + [np.asarray(r.coords) for r in p.interiors]
            pts = [np.round(np.stack([r[:, 0] / px, H - r[:, 1] / px], 1)).astype(np.int32) for r in rings]
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, pts[:1], 1)
            for q in pts[1:]:
                cv2.fillPoly(m, [q], 0)
            img[m > 0] = bgr
    return img


def _lab(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255.0
    lab[..., 1:] -= 128
    return lab


def image_loss(render, src, px, blur_mm=1.0):
    from skimage.metrics import structural_similarity
    src = cv2.resize(src, (render.shape[1], render.shape[0]), interpolation=cv2.INTER_AREA)
    s = blur_mm / px
    a, b = _lab(cv2.GaussianBlur(render, (0, 0), s)), _lab(cv2.GaussianBlur(src, (0, 0), s))
    color = float(np.linalg.norm(a - b, axis=2).mean())
    ssim = structural_similarity(a[..., 0], b[..., 0], data_range=100.0)
    # edges: design shape boundaries vs photo edges, F1 with 1 mm tolerance
    e1 = cv2.Canny(cv2.GaussianBlur(render, (0, 0), 0.6 / px), 30, 90) > 0
    e2 = cv2.Canny(cv2.GaussianBlur(src, (0, 0), 0.6 / px), 30, 90) > 0
    tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(1.0 / px) + 1,) * 2)
    d1, d2 = cv2.dilate(e1.astype(np.uint8), tol) > 0, cv2.dilate(e2.astype(np.uint8), tol) > 0
    prec = (e1 & d2).sum() / max(1, e1.sum()); rec = (e2 & d1).sum() / max(1, e2.sum())
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    out = dict(color_dE=round(color, 2), structure=round(1 - ssim, 4), edge=round(1 - f1, 4))
    out["total"] = round(color / 20 + out["structure"] + out["edge"], 4)  # dE 20 ~ "clearly different colour"
    return out
