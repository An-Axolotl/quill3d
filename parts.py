"""Split a photo into shape-preserving parts (SAM automatic masks; felzenszwalb fallback).

parts_labelmap(img_bgr, ...) -> int32 label map (0..N-1), every pixel assigned.
Smaller masks are painted over larger ones so a blossom keeps its shape inside the tree mask.
"""
import os
import math
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "models", "sam_vit_b_01ec64.pth")


def sam_masks(img_rgb, points_per_side=48, crop_layers=1, crop_downscale=2, iou=0.80, stab=0.88):
    """crop_layers=2 re-runs SAM on zoomed 2x2 and 4x4 crops -> individual small shapes (single blossoms)."""
    import torch
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    sam = sam_model_registry["vit_b"](checkpoint=CKPT).to("cuda" if torch.cuda.is_available() else "cpu")
    gen = SamAutomaticMaskGenerator(sam, points_per_side=points_per_side, pred_iou_thresh=iou,
                                    stability_score_thresh=stab, crop_n_layers=crop_layers,
                                    crop_n_points_downscale_factor=crop_downscale, min_mask_region_area=20,
                                    points_per_batch=256)
    with torch.inference_mode():
        ms = gen.generate(img_rgb)
    del sam
    torch.cuda.empty_cache()
    return [m["segmentation"] for m in ms]


def parts_labelmap(img_bgr, min_px=12, use_sam=True, points_per_side=48, crop_layers=1, cache=None,
                   segmenter="sam", blossoms=False, **sam_kw):
    """segmenter: sam | sam2 | vector | fz. blossoms: per-flower prompted masks painted on top.
    Returns (label map, list of blossom (row, col, r) per label or None)."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["L"], (z["B"].item() if "B" in z else {})
    H, W = img_bgr.shape[:2]
    lab = np.full((H, W), -1, np.int32)
    masks = []
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    try:
        if segmenter == "sam" and use_sam and os.path.exists(CKPT):
            masks = sorted(sam_masks(rgb, points_per_side, crop_layers, **sam_kw), key=lambda m: -m.sum())
        elif segmenter == "sam2" and os.path.exists(SAM2_CKPT):
            masks = sorted(sam2_masks(rgb, points_per_side, crop_layers, **sam_kw), key=lambda m: -m.sum())
        elif segmenter == "vector":
            masks = vector_masks(img_bgr)
    except Exception as e:  # missing package / GPU: fall back to superpixels
        import traceback; traceback.print_exc()
        print("segmenter unavailable:", e)
    n = 0
    for m in masks:  # sam: large first, small painted on top; vector: svg stacking order
        lab[m] = n
        n += 1
    bl = {}
    if blossoms:
        cs = blossom_centers(img_bgr)
        pm = prompt_blossoms(img_bgr, cs, use_sam2=(segmenter != "sam"))
        print(f"blossoms: {len(cs)} centres, {len(pm)} masks")
        for (c, m) in sorted(pm, key=lambda t: -t[1].sum()):
            lab[m] = n
            bl[n] = c
            n += 1
    # pixels SAM left out -> edge-following superpixels
    from skimage.segmentation import felzenszwalb
    rest = lab < 0
    if rest.any():
        fz = felzenszwalb(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), scale=60, sigma=0.6, min_size=min_px)
        for v in np.unique(fz[rest]):
            sel = rest & (fz == v)
            if sel.sum():
                lab[sel] = n
                n += 1
    # split disconnected pieces, merge tiny ones into their most common neighbour
    out = np.zeros((H, W), np.int32)
    k = 0
    blk = {}
    for v in range(n):
        sel = (lab == v).astype(np.uint8)
        if not sel.any():
            continue
        nc, cc, st, _ = cv2.connectedComponentsWithStats(sel, connectivity=4)
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if nc > 1 else 1
        for c in range(1, nc):
            out[cc == c] = k
            if v in bl and c == big:
                blk[k] = bl[v]
            k += 1
    for _ in range(3):
        cnt = np.bincount(out.ravel(), minlength=k)
        small = np.nonzero(cnt < min_px)[0]
        if not len(small):
            break
        for v in small:
            sel = out == v
            if not sel.any():
                continue
            ring = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~sel
            nb = out[ring]
            if len(nb):
                out[sel] = np.bincount(nb).argmax()
    uq, out = np.unique(out, return_inverse=True)
    out = out.reshape(H, W).astype(np.int32)
    remap = {int(o): i for i, o in enumerate(uq)}
    blk = {remap[k_]: c for k_, c in blk.items() if k_ in remap and (out == remap[k_]).sum() > 0.25 * math.pi * c[2] ** 2}
    if cache:
        np.savez_compressed(cache, L=out, B=np.array(blk, dtype=object))
    return out, blk


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1])
    L, _ = parts_labelmap(img)
    rng = np.random.default_rng(0)
    col = rng.integers(40, 255, (L.max() + 1, 3)).astype(np.uint8)
    vis = col[L]
    edges = cv2.Canny(L.astype(np.uint8) * 7 % 255, 1, 1) > 0
    vis[edges] = 0
    cv2.imwrite(sys.argv[2], np.hstack([img, vis]))
    print("parts:", L.max() + 1)


# ---------------------------------------------------------------- alternative segmenters
SAM2_CKPT = os.path.join(HERE, "models", "sam2.1_hiera_large.pt")


def _sam2_model():
    import torch
    from sam2.build_sam import build_sam2
    return build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", SAM2_CKPT, device="cuda" if torch.cuda.is_available() else "cpu")


def sam2_masks(img_rgb, points_per_side=48, crop_layers=2, crop_downscale=1, iou=0.75, stab=0.85):
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    m = _sam2_model()
    gen = SAM2AutomaticMaskGenerator(m, points_per_side=points_per_side, points_per_batch=128, pred_iou_thresh=iou,
                                     stability_score_thresh=stab, crop_n_layers=crop_layers,
                                     crop_n_points_downscale_factor=crop_downscale, min_mask_region_area=20,
                                     use_m2m=True, multimask_output=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ms = gen.generate(img_rgb)
    del m, gen
    torch.cuda.empty_cache()
    return [x["segmentation"] for x in ms]


def vector_masks(img_bgr, speckle=2, color_precision=6, layer_difference=16):
    """Colour vectorisation (vtracer, stacked polygons) -> masks in paint order."""
    import vtracer, re, tempfile
    c = vtracer.Config(); c.mode = "polygon"; c.filter_speckle = speckle
    c.color_precision = color_precision; c.layer_difference = layer_difference
    with tempfile.TemporaryDirectory() as td:
        ip, op = os.path.join(td, "in.png"), os.path.join(td, "out.svg")
        cv2.imwrite(ip, img_bgr)
        vtracer.convert_file(ip, op, c)
        svg = open(op).read()
    H, W = img_bgr.shape[:2]
    masks = []
    for m in re.finditer(r'<path d="([^"]+)"[^>]*?(?:transform="translate\(([-\d.]+),([-\d.]+)\)")?', svg):
        d, tx, ty = m.group(1), float(m.group(2) or 0), float(m.group(3) or 0)
        polys, cur, pos = [], [], np.zeros(2)
        for cmd, args in re.findall(r"([MmLlZz])([^MmLlZz]*)", d):
            nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", args)]
            pts = [nums[i:i + 2] for i in range(0, len(nums) - 1, 2)]
            if cmd in "Mm":
                if cur: polys.append(cur)
                pos = (pos + pts[0]) if (cmd == "m" and cur) else np.array(pts[0], float)
                cur = [pos.copy()]; pts = pts[1:]; cmd = "l" if cmd == "m" else "L"
            for p in pts:
                pos = pos + p if cmd == "l" else np.array(p, float)
                cur.append(pos.copy())
            if cmd in "Zz" and cur:
                polys.append(cur); cur = []
        if cur: polys.append(cur)
        mk = np.zeros((H, W), np.uint8)
        # even-odd fill: holes are subpaths
        for p in polys:
            q = np.round(np.array(p) + [tx, ty]).astype(np.int32)
            if len(q) >= 3:
                tmp = np.zeros_like(mk); cv2.fillPoly(tmp, [q], 1); mk ^= tmp
        if mk.any():
            masks.append(mk.astype(bool))
    return masks  # paint order = svg order (background first)


def blossom_centers(img_bgr, min_r=5, max_r=16, thresh=0.04, chroma_min=14):
    """Blob centres of bright, pink-ish (chromatic) blossoms: LoG on lightness inside the chromatic mask."""
    from skimage.feature import blob_log
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    a_, b_ = lab[..., 1] - 128, lab[..., 2] - 128
    pinkish = (a_ > 6) & (chroma > chroma_min) & (b_ > -0.45 * a_)  # pink, not lavender sky / mountains
    pinkish = cv2.morphologyEx(pinkish.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    im = np.where(pinkish, L, 0)
    blobs = blob_log(im, min_sigma=min_r / 1.414, max_sigma=max_r / 1.414, num_sigma=8, threshold=thresh, overlap=0.3)
    keep = [(int(y), int(x), s * 1.414) for y, x, s in blobs if pinkish[int(y), int(x)]]
    return keep  # (row, col, radius px)


def prompt_blossoms(img_bgr, centers, use_sam2=True):
    """One positive click per centre -> the flower-sized mask (area close to the blob's)."""
    import torch
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if use_sam2 and os.path.exists(SAM2_CKPT):
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        pred = SAM2ImagePredictor(_sam2_model())
    else:
        from segment_anything import sam_model_registry, SamPredictor
        pred = SamPredictor(sam_model_registry["vit_b"](checkpoint=CKPT).to("cuda"))
    out = []
    import contextlib
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if use_sam2 and os.path.exists(SAM2_CKPT) else contextlib.nullcontext()
    with torch.inference_mode(), ac:
        pred.set_image(rgb)
        for (y, x, r) in centers:
            ms, sc, _ = pred.predict(point_coords=np.array([[x, y]], np.float32), point_labels=np.array([1]),
                                     multimask_output=True)
            exp = math.pi * r * r
            best, bs = None, -1e9
            for m, s in zip(ms, sc):
                a = m.sum()
                if a < 0.15 * exp or a > 6.0 * exp:
                    continue
                score = float(s) - abs(math.log(a / exp)) * 0.3
                if score > bs:
                    best, bs = m.astype(bool), score
            if best is not None:
                out.append(((y, x, r), best))
    del pred
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- SAM 3 (text-prompted instances)
def load_sam3():
    import torch
    from transformers import Sam3Processor, Sam3Model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return Sam3Model.from_pretrained("facebook/sam3").to(dev).eval(), Sam3Processor.from_pretrained("facebook/sam3")


def sam3_masks(img_bgr, prompt="cherry blossom flower", tiles=(1, 2, 3, 4, 6), thr=0.4, mask_thr=0.5, overlap=0.25, mp=None):
    """All instances of a text concept. Runs on the whole image and on zoomed tiles (small flowers);
    masks are mapped back to full resolution. Needs access to the gated facebook/sam3 checkpoint."""
    import torch
    from PIL import Image
    from transformers import Sam3Processor, Sam3Model
    model, proc = mp if mp else load_sam3()
    dev = next(model.parameters()).device
    H, W = img_bgr.shape[:2]
    out = []
    for t in tiles:
        th, tw = H / t, W / t
        for i in range(t):
            for j in range(t):
                # 15% overlap between tiles so flowers on a seam are whole in one tile
                y0, y1 = max(0, int(i * th - overlap * th)), min(H, int((i + 1) * th + overlap * th))
                x0, x1 = max(0, int(j * tw - overlap * tw)), min(W, int((j + 1) * tw + overlap * tw))
                crop = Image.fromarray(cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
                inp = proc(images=crop, text=prompt, return_tensors="pt").to(dev)
                with torch.inference_mode():
                    o = model(**inp)
                r = proc.post_process_instance_segmentation(o, threshold=thr, mask_threshold=mask_thr,
                                                            target_sizes=inp.get("original_sizes").tolist())[0]
                for m, s in zip(r["masks"], r["scores"]):
                    m = m.cpu().numpy().astype(bool)
                    # cut by an interior tile seam: the overlapping neighbour tile has it whole
                    if (y0 > 0 and m[0].any()) or (y1 < H and m[-1].any()) or \
                       (x0 > 0 and m[:, 0].any()) or (x1 < W and m[:, -1].any()):
                        if t > 1:
                            continue
                    full = np.zeros((H, W), bool)
                    full[y0:y1, x0:x1] = m
                    out.append((float(s), full))
    if not mp:
        del model
        torch.cuda.empty_cache()
    # de-duplicate across tiles (IoU > 0.5 keeps the higher score)
    out.sort(key=lambda t: -t[0])
    keep = []
    for s, m in out:
        a = m.sum()
        if a < 6:
            continue
        if any((m & k).sum() / max(1, (m | k).sum()) > 0.5 for _, k in keep):
            continue
        keep.append((s, m))
    return keep
