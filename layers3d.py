"""Photo -> layered paper-art relief for 3D printing (SAM 3 + Depth Anything V2 + Florence-2).

  1. concepts   Florence-2 captions the image and grounds its noun phrases -> SAM 3 text prompts
                (plus --prompts you give).
  2. instances  SAM 3 segments every instance of each concept (tiled for small things); pixels no concept
                covers are filled from SAM (ViT-B) automatic parts.
  3. depth      Depth Anything V2 (relative inverse depth) per instance.
  4. layers     occlusion graph: contained-in -> in front; touching -> the nearer side of the shared
                boundary is in front.  Greedy DAG + longest path = layer index, compressed to --layers.
  5. vectors    per layer, instances become smoothed polygons (SVG cut sheets, amodal backs).
  6. print      sheet l = everything at layer >= l, slab [top(l-1), top(l)], coloured by the instance it
                belongs to (<= 4 filaments), extruded to STL, Bambu 3MF, sliced to gcode.

python layers3d.py examples/inputs/cherry_blossom.jpg work/cherry_layers --layers 6 --slice 1
"""
import argparse, json, os, sys, math, hashlib
import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

import quill as Q

SMALL_WORDS = ("flower", "blossom", "petal", "leaf", "bird", "star", "berry", "bud")


# ---------------- 1. concepts ----------------
def florence_concepts(img_bgr, model_id="florence-community/Florence-2-large"):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    m = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    p = AutoProcessor.from_pretrained(model_id)

    def run(task, text=""):
        inp = p(text=task + text, images=img, return_tensors="pt").to("cuda", torch.float16)
        g = m.generate(**inp, max_new_tokens=256, num_beams=3)
        return p.post_process_generation(p.batch_decode(g, skip_special_tokens=False)[0], task=task, image_size=img.size)[task]

    cap = run("<MORE_DETAILED_CAPTION>")
    grounded = run("<CAPTION_TO_PHRASE_GROUNDING>", cap)
    od = run("<OD>")
    del m
    torch.cuda.empty_cache()
    phrases = []
    for lab in list(grounded.get("labels", [])) + list(od.get("labels", [])):
        lab = lab.strip().lower()
        for art in ("the ", "a ", "an "):
            if lab.startswith(art):
                lab = lab[len(art):]
        if lab and lab not in phrases and len(lab) < 40 and lab not in ("image", "illustration", "digital illustration", "mood", "overall mood", "sense", "serenity", "tranquility", "display", "color", "landscape"):
            phrases.append(lab)
    return cap, phrases


SCENE_PHRASES = ["river", "water", "hills", "rocks", "tree", "tree trunk", "sky", "mountains",
                 "clouds", "ground", "grass", "building", "person", "animal"]


def florence_boxes(img_bgr, caption, extra, cache_dir, model_id="florence-community/Florence-2-large"):
    """grounded boxes for the caption's phrases + scene phrases + class-agnostic region proposals."""
    key = hashlib.sha1(img_bgr.tobytes()).hexdigest()[:10]
    f = os.path.join(cache_dir, f"fboxes_{key}.json")
    if os.path.exists(f):
        return json.load(open(f))
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    m = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16).to("cuda").eval()
    p = AutoProcessor.from_pretrained(model_id)

    def run(task, text=""):
        inp = p(text=task + text, images=img, return_tensors="pt").to("cuda", torch.float16)
        g = m.generate(**inp, max_new_tokens=1024, num_beams=3)
        return p.post_process_generation(p.batch_decode(g, skip_special_tokens=False)[0], task=task, image_size=img.size)[task]
    out = []
    r = run("<CAPTION_TO_PHRASE_GROUNDING>", caption)
    out += [(lb.lower().replace("the ", "").strip(), list(map(float, b))) for lb, b in zip(r["labels"], r["bboxes"])]
    for ph in list(dict.fromkeys(SCENE_PHRASES + extra)):
        r = run("<CAPTION_TO_PHRASE_GROUNDING>", ph)
        out += [(ph, list(map(float, b))) for b in r["bboxes"]]
    for task in ("<REGION_PROPOSAL>", "<OD>", "<DENSE_REGION_CAPTION>"):
        r = run(task)
        out += [((lb or "proposal").lower(), list(map(float, b))) for lb, b in zip(r.get("labels", [""] * len(r["bboxes"])), r["bboxes"])]
    del m
    torch.cuda.empty_cache()
    json.dump(out, open(f, "w"))
    return out


def box_instances(img_bgr, boxes, cache_dir, max_box_frac=0.85, min_iou=0.7):
    """SAM 3 (promptable tracker head) segments the object in each Florence box."""
    H, W = img_bgr.shape[:2]
    boxes = [(lb, b) for lb, b in boxes if (b[2] - b[0]) * (b[3] - b[1]) <= max_box_frac * H * W]
    key = hashlib.sha1(img_bgr.tobytes() + json.dumps(boxes).encode()).hexdigest()[:10]
    f = os.path.join(cache_dir, f"boxmasks_{key}.npz")
    if os.path.exists(f):
        z = np.load(f)
        M, S = z["M"], z["S"]
    else:
        import torch
        from PIL import Image
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        tm = Sam3TrackerModel.from_pretrained("facebook/sam3").to("cuda").eval()
        tp = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
        img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inp = tp(images=img, input_boxes=[[b for _, b in boxes]], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            o = tm(**inp, multimask_output=False)
        M = tp.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"])[0][:, 0].numpy() > 0
        S = o.iou_scores[0, :, 0].float().cpu().numpy()
        del tm
        torch.cuda.empty_cache()
        np.savez_compressed(f, M=M, S=S)
    out = []
    for (lb, b), m, s in zip(boxes, M, S):
        if s >= min_iou and m.sum() > 0:
            out.append(dict(label=lb, score=float(s), mask=m.astype(bool), kind="region"))
    return out


# ---------------- 2. instances ----------------
def sam3_instances(img_bgr, prompts, cache_dir, thr=0.4):
    from parts import load_sam3, sam3_masks
    H, W = img_bgr.shape[:2]
    key = hashlib.sha1(img_bgr.tobytes()).hexdigest()[:10]
    out, mp = [], None
    for pr in prompts:
        f = os.path.join(cache_dir, f"l3_{key}_{pr.replace(' ', '_')}.npz")
        if os.path.exists(f):
            z = np.load(f)
            ms = list(zip(z["S"], z["M"]))
        else:
            mp = mp or load_sam3()
            small = any(w in pr for w in SMALL_WORDS)
            ms = sam3_masks(img_bgr, pr, tiles=(1, 2, 3, 4, 6) if small else (1, 2), thr=thr, mp=mp)
            np.savez_compressed(f, S=np.array([s for s, _ in ms], np.float32),
                                M=np.array([m for _, m in ms]) if ms else np.zeros((0, H, W), bool))
        for s, m in ms:
            out.append(dict(label=pr, score=float(s), mask=m.astype(bool)))
        print(f"  SAM 3 '{pr}': {len(ms)}")
    if mp:
        import torch
        del mp
        torch.cuda.empty_cache()
    return out


def depth_map(img_bgr, cache_dir, model_id="depth-anything/Depth-Anything-V2-Large-hf"):
    key = hashlib.sha1(img_bgr.tobytes()).hexdigest()[:10]
    f = os.path.join(cache_dir, f"depth_{key}.npy")
    if os.path.exists(f):
        return np.load(f)
    import torch
    from PIL import Image
    from transformers import pipeline
    dp = pipeline("depth-estimation", model=model_id, device=0)
    d = dp(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))["predicted_depth"].squeeze().float().cpu().numpy()
    del dp
    torch.cuda.empty_cache()
    d = cv2.resize(d, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(d, [1, 99])
    d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)   # 1 = nearest
    np.save(f, d)
    return d


def clean_instances(inst, H, W, min_px, max_frac=0.9):
    """drop near-duplicates (IoU>0.7 keeps the higher score) and degenerate masks."""
    inst = [e for e in inst if min_px <= e["mask"].sum() <= max_frac * H * W]
    inst.sort(key=lambda e: (e.get("kind") != "thing", -e["score"]))   # prompted things win duplicates
    keep = []
    for e in inst:
        m = e["mask"]
        ys, xs = np.nonzero(m)
        e["bbox"] = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        dup = False
        for k in keep:
            if not boxes_touch(e["bbox"], k["bbox"], 0):
                continue
            y0, y1, x0, x1 = union_box(e["bbox"], k["bbox"])
            a, b = m[y0:y1, x0:x1], k["mask"][y0:y1, x0:x1]
            if (a & b).sum() / max(1, (a | b).sum()) > 0.7:
                dup = True
                break
        if not dup:
            keep.append(e)
    return keep


def boxes_touch(a, b, pad):
    return not (a[1] + pad <= b[0] or b[1] + pad <= a[0] or a[3] + pad <= b[2] or b[3] + pad <= a[2])


def union_box(a, b):
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])


def fill_gaps(inst, img_bgr, cache_dir, min_px, shape):
    """pixels no SAM 3 instance covers -> SAM automatic parts (cached labelmap, computed on the original image), as extra instances."""
    from parts import parts_labelmap
    H, W = shape
    cov = np.zeros((H, W), bool)
    for e in inst:
        cov |= e["mask"]
    tag = "sam_p48_c2d1_i0.75_s0.85_b0"
    P, _ = parts_labelmap(img_bgr, use_sam=True, points_per_side=48, crop_layers=2, segmenter="sam", blossoms=False,
                          cache=os.path.join(cache_dir, f"parts_{tag}_{hashlib.sha1(img_bgr.tobytes()).hexdigest()[:10]}.npz"),
                          crop_downscale=1, iou=0.75, stab=0.85)
    P = cv2.resize(P.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    gap = ~cov
    added = 0
    for p in np.unique(P[gap]):
        m = (P == p) & gap
        n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            mk = cc == k
            if mk.sum() >= min_px:
                ys, xs = np.nonzero(mk)
                inst.append(dict(label="region", score=0.0, mask=mk, bbox=(ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)))
                added += 1
    # any remaining crumbs: nearest instance takes them (no holes in the print)
    return inst, added


# ---------------- 4. layers ----------------
def order_layers(inst, depth, K, tau=0.03, ring=3):
    N = len(inst)
    for e in inst:
        e["depth"] = float(np.median(depth[e["mask"]]))
        e["area"] = int(e["mask"].sum())
    k3 = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    edges = []   # (weight, front, back)
    for i in range(N):
        for j in range(i + 1, N):
            a, b = inst[i], inst[j]
            if not boxes_touch(a["bbox"], b["bbox"], ring + 1):
                continue
            y0, y1, x0, x1 = union_box(a["bbox"], b["bbox"])
            y0, x0 = max(0, y0 - ring), max(0, x0 - ring)
            ma, mb = a["mask"][y0:y1 + ring, x0:x1 + ring], b["mask"][y0:y1 + ring, x0:x1 + ring]
            ov = (ma & mb).sum()
            if ov > 0.5 * min(a["area"], b["area"]):
                # one sits on the other: the smaller (contained) one is in front
                f, k = (i, j) if a["area"] < b["area"] else (j, i)
                edges.append((1.0 + ov / min(a["area"], b["area"]), f, k))
                continue
            da = cv2.dilate(ma.astype(np.uint8), k3) > 0
            db = cv2.dilate(mb.astype(np.uint8), k3) > 0
            band_a = ma & db & ~mb       # a's side of the shared boundary
            band_b = mb & da & ~ma
            if band_a.sum() < 4 or band_b.sum() < 4:
                if ov > 0:
                    f, k = (i, j) if a["depth"] > b["depth"] else (j, i)
                    edges.append((0.2, f, k))
                continue
            dd = depth[y0:y1 + ring, x0:x1 + ring]
            za, zb = float(np.median(dd[band_a])), float(np.median(dd[band_b]))
            if abs(za - zb) < tau:
                continue
            f, k = (i, j) if za > zb else (j, i)
            edges.append((abs(za - zb) * min(band_a.sum(), band_b.sum()) ** 0.5, f, k))
    # greedy DAG: strongest constraints first, skip any that would close a cycle
    edges.sort(reverse=True)
    behind = [set() for _ in range(N)]   # behind[f] = instances directly behind f
    reach = [set([i]) for i in range(N)]  # reach[i] = everything at or behind i (transitive)
    kept = 0
    for w, f, k in edges:
        if f in reach[k]:
            continue          # k is already (transitively) in front of f
        behind[f].add(k)
        kept += 1
        add = reach[k]
        for i in range(N):
            if f in reach[i]:
                reach[i] |= add
    # longest path from the back
    lev = [None] * N

    def level(i):
        if lev[i] is None:
            lev[i] = 0
            lev[i] = 1 + max((level(k) for k in behind[i]), default=-1)
        return lev[i]
    sys.setrecursionlimit(100000)
    L = np.array([level(i) for i in range(N)])
    # compress to K layers (monotone, keeps every kept constraint non-strict) - blend with depth for ties
    score = L + 0.5 * np.array([e["depth"] for e in inst])
    ranks = np.argsort(np.argsort(score))
    uniq = np.unique(L)
    if len(uniq) <= K:
        lay = np.searchsorted(uniq, L)
    else:
        lay = np.floor(np.interp(L, [L.min(), L.max()], [0, K - 1 + 0.999])).astype(int)
    for e, l in zip(inst, lay):
        e["layer"] = int(l)
    return len(edges), kept


# ---------------- 5. vectors ----------------
def chaikin(pts, it=2):
    for _ in range(it):
        q = 0.75 * pts + 0.25 * np.roll(pts, -1, 0)
        r = 0.25 * pts + 0.75 * np.roll(pts, -1, 0)
        pts = np.empty((2 * len(pts), 2)); pts[0::2] = q; pts[1::2] = r
    return pts


def vectorize(mask, px, H, eps=0.6, smooth=2, min_area_mm=0.3):
    """raster mask -> smoothed shapely (Multi)Polygon in mm (y up)."""
    up = 2
    m = cv2.resize(mask.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return Polygon()
    polys = []
    s = px / up

    def tomm(c):
        c = cv2.approxPolyDP(c, eps * up, True)[:, 0, :].astype(float)
        if len(c) < 3:
            return None
        c = chaikin(c, smooth)
        return np.stack([c[:, 0] * s, (H * up - c[:, 1]) * s], 1)
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1:
            continue
        sh = tomm(c)
        if sh is None:
            continue
        holes = []
        ch = hier[0][i][2]
        while ch != -1:
            h = tomm(cnts[ch])
            if h is not None and len(h) >= 3:
                holes.append(h)
            ch = hier[0][ch][0]
        p = Polygon(sh, holes).buffer(0)
        if p.area >= min_area_mm:
            polys.append(p)
    return unary_union(polys) if polys else Polygon()


def svg_sheet(path, geoms, W_mm, H_mm):
    """geoms: [(hex, geometry)] -> an SVG cut sheet (mm units)."""
    def ring(c):
        return "M " + " L ".join(f"{x:.2f},{H_mm - y:.2f}" for x, y in c.coords) + " Z"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_mm:.1f}mm" height="{H_mm:.1f}mm" viewBox="0 0 {W_mm:.2f} {H_mm:.2f}">']
    for col, g in geoms:
        for p in getattr(g, "geoms", [g]):
            if p.is_empty or p.geom_type != "Polygon":
                continue
            d = ring(p.exterior) + " " + " ".join(ring(r) for r in p.interiors)
            out.append(f'<path d="{d}" fill="{col}" fill-rule="evenodd" stroke="#000" stroke-width="0.15"/>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("out")
    ap.add_argument("--width", type=float, default=150.0)
    ap.add_argument("--px", type=float, default=0.25, help="mm per working pixel")
    ap.add_argument("--colors", default="auto", help="1-4, or auto = as many distinct colours as the image has")
    ap.add_argument("--print-palette", default="basic", help="'basic' = closest basic filament colours, comma hex/names, or ''")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--base", type=float, default=0.8, help="base plate thickness (mm)")
    ap.add_argument("--step", type=float, default=0.8, help="height per layer (mm)")
    ap.add_argument("--prompts", default="", help="extra SAM 3 prompts, comma separated")
    ap.add_argument("--no-florence", action="store_true")
    ap.add_argument("--mode", default="boxes", choices=["boxes", "text"],
                    help="boxes: Florence-2 boxes -> SAM 3 box masks (scene parts) + SAM 3 text for --thing-prompts")
    ap.add_argument("--thing-max-ratio", type=float, default=5.0, help="drop a thing mask bigger than this x the median of its prompt (cluster masks)")
    ap.add_argument("--things-on-top", type=int, default=1, help="prompted things own their mask pixels (not hidden by the depth order)")
    ap.add_argument("--thing-prompts", default="", help="small repeated things, SAM 3 text prompts (tiled)")
    ap.add_argument("--min-mm2", type=float, default=0.6, help="smallest instance kept (mm^2)")
    ap.add_argument("--amodal", type=float, default=2.0, help="back shapes continue this far (mm) under front ones")
    ap.add_argument("--cache-dir", default="work/l3cache")
    ap.add_argument("--split-mm2", type=float, default=60.0, help="regions bigger than this are split into SAM colour parts")
    ap.add_argument("--layer-h", type=float, default=0.2)
    ap.add_argument("--slice", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache_dir, exist_ok=True)
    img0 = cv2.imread(a.image)
    h0, w0 = img0.shape[:2]

    # 1. concepts
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    cap = ""
    if not a.no_florence:
        cf = os.path.join(a.cache_dir, f"florence_{hashlib.sha1(img0.tobytes()).hexdigest()[:10]}.json")
        if os.path.exists(cf):
            cap, ph = json.load(open(cf))
        else:
            cap, ph = florence_concepts(img0)
            json.dump([cap, ph], open(cf, "w"))
        print("Florence-2 caption:", cap)
        print("Florence-2 concepts:", ph)
        prompts = list(dict.fromkeys(prompts + ph))
    # 2-3. instances + depth (at the original resolution)
    if a.mode == "boxes":
        bx = florence_boxes(img0, cap, [p for p in prompts], a.cache_dir)
        inst = box_instances(img0, bx, a.cache_dir)
        print("Florence boxes:", len(bx), "-> SAM 3 box masks kept:", len(inst), sorted({e['label'] for e in inst}))
        thing = [p.strip() for p in a.thing_prompts.split(",") if p.strip()]
        th = sam3_instances(img0, thing, a.cache_dir)
        if th:   # one thing per mask: drop cluster / whole-crown masks (compared within each prompt)
            med = {l: np.median([e["mask"].sum() for e in th if e["label"] == l]) for l in {e["label"] for e in th}}
            th = [e for e in th if e["mask"].sum() <= a.thing_max_ratio * med[e["label"]]]
        for e in th:
            e["kind"] = "thing"
            inst.append(e)
        print("things:", len(th))
    else:
        inst = sam3_instances(img0, prompts, a.cache_dir)
    depth0 = depth_map(img0, a.cache_dir)
    # working resolution
    Wp = int(round(a.width / a.px)); Hp = int(round(h0 * Wp / w0))
    img = cv2.resize(img0, (Wp, Hp), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth0, (Wp, Hp), interpolation=cv2.INTER_LINEAR)
    for e in inst:
        e["mask"] = cv2.resize(e["mask"].astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
    min_px = int(a.min_mm2 / a.px ** 2)
    inst = clean_instances(inst, Hp, Wp, min_px)
    print("SAM 3 instances:", len(inst))
    inst, ng = fill_gaps(inst, img0, a.cache_dir, min_px, (Hp, Wp))
    print("gap regions added:", ng)
    ne, nk = order_layers(inst, depth, a.layers)
    print(f"occlusion constraints: {ne}, kept acyclic: {nk}")

    # visible owner per pixel: paint back -> front
    own = np.full((Hp, Wp), -1, np.int32)
    for i in sorted(range(len(inst)), key=lambda i: (inst[i]["layer"], inst[i]["depth"])):
        own[inst[i]["mask"]] = i
    if a.things_on_top:
        # prompted things (boat, mountain) are exact visible masks: they own their pixels whatever the depth order
        for i in sorted(range(len(inst)), key=lambda i: -inst[i]["mask"].sum()):
            if inst[i].get("kind") == "thing":
                own[inst[i]["mask"]] = i
    if (own < 0).any():   # crumbs nobody owns: nearest owner
        hole = own < 0
        _, idx = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(idx.max() + 1, np.int32); lut[idx[~hole]] = own[~hole]
        own[hole] = lut[idx[hole]]
    keep = np.unique(own)
    inst = [inst[i] for i in keep]
    remap = np.zeros(own.max() + 1, np.int32); remap[keep] = np.arange(len(keep)); own = remap[own]
    for i, e in enumerate(inst):
        e["vis"] = own == i

    # colours: instance mean colour (visible part) -> k-means -> clean filament colours
    from sklearn.cluster import KMeans
    from scipy.optimize import linear_sum_assignment
    labf = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); labf[..., 0] *= 100 / 255; labf[..., 1:] -= 128
    ml = np.array([labf[e["vis"]].mean(0) for e in inst]); area = np.array([e["vis"].sum() for e in inst], float)
    if a.colors == "auto":
        sm_ = cv2.resize(img, None, fx=min(1, 600 / max(img.shape[:2])), fy=min(1, 600 / max(img.shape[:2])), interpolation=cv2.INTER_AREA)
        lab_ = cv2.cvtColor(sm_, cv2.COLOR_BGR2LAB).astype(np.float32); lab_[..., 0] *= 100 / 255; lab_[..., 1:] -= 128
        a.colors = Q.count_colors(lab_)
        print("auto colours:", a.colors)
    n = min(int(a.colors), len(inst))
    km = KMeans(n, n_init=10, random_state=0).fit(ml * [0.7, 1, 1], sample_weight=area)
    cents = km.cluster_centers_ / [0.7, 1, 1]
    cl = km.labels_
    pp = Q.palette_spec(a.print_palette) or []
    if len(pp) >= n:
        cols, _ = Q.match_palette(cents, pp)
    else:
        cols = [Q.rgb2hex(cv2.cvtColor(np.uint8([[[c[0] * 2.55, c[1] + 128, c[2] + 128]]]), cv2.COLOR_LAB2RGB)[0, 0]) for c in cents]
    for e, c in zip(inst, cl):
        e["col"] = int(c)

    # decomposition for quill_parts (--segmenter npz): visible owner + layer per pixel, at the original size
    LAYER_ = np.array([e["layer"] for e in inst])[own]
    # colour detail: big scene regions are split by SAM's automatic parts (layers/outlines stay from the region)
    from parts import parts_labelmap
    tag = "sam_p48_c2d1_i0.75_s0.85_b0"
    AP, _ = parts_labelmap(img0, use_sam=True, points_per_side=48, crop_layers=2, segmenter="sam", blossoms=False,
                           cache=os.path.join(a.cache_dir, f"parts_{tag}_{hashlib.sha1(img0.tobytes()).hexdigest()[:10]}.npz"),
                           crop_downscale=1, iou=0.75, stab=0.85)
    AP = cv2.resize(AP.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    big = np.array([e.get("kind", "region") != "thing" and e["vis"].sum() > a.split_mm2 / a.px ** 2 for e in inst])
    sub = np.where(big[own], own.astype(np.int64) * (AP.max() + 1) + AP, own.astype(np.int64) * (AP.max() + 1) - 1)
    _, sub = np.unique(sub, return_inverse=True)
    sub = sub.reshape(Hp, Wp)
    print("parts after colour split:", sub.max() + 1)
    np.savez_compressed(os.path.join(a.out, "decomp.npz"),
                        P=cv2.resize(sub.astype(np.float32), (w0, h0), interpolation=cv2.INTER_NEAREST).astype(np.int32),
                        OWN=cv2.resize(own.astype(np.float32), (w0, h0), interpolation=cv2.INTER_NEAREST).astype(np.int32),
                        LAY=cv2.resize(LAYER_.astype(np.float32), (w0, h0), interpolation=cv2.INTER_NEAREST).astype(np.int32),
                        labels=np.array([e["label"] for e in inst]), kinds=np.array([e.get("kind", "region") for e in inst]))

    # 5. amodal footprints: each shape continues under the shapes in front of it (closing radius --amodal)
    K = max(e["layer"] for e in inst) + 1
    LAYER = np.array([e["layer"] for e in inst])[own]
    r = max(1, int(round(a.amodal / a.px)))
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    for e in inst:
        front = LAYER > e["layer"]
        cl_ = cv2.morphologyEx(e["vis"].astype(np.uint8), cv2.MORPH_CLOSE, kk) > 0
        e["amodal"] = e["vis"] | (cl_ & front)

    # 6. print bodies: sheet l (z in [top(l-1), top(l)]) = all pixels whose visible layer >= l.
    #    Within sheet l a pixel takes the colour of its layer-l shape (amodal) if any, else its visible shape's.
    tops = [a.base + a.step * (l + 1) for l in range(K)]
    W_mm, H_mm = Wp * a.px, Hp * a.px
    VCOL = np.array([e["col"] for e in inst])[own]
    bodies = {c: [] for c in range(n)}
    sheets_svg = []
    for l in range(K):
        z0 = 0.0 if l == 0 else tops[l - 1]
        region = LAYER >= l
        colmap = np.where(region, VCOL, -1)
        for e in inst:
            if e["layer"] == l:
                colmap[e["amodal"] & region] = e["col"]
        geoms = []
        for c in range(n):
            m = colmap == c
            if m.sum() < 2:
                continue
            g = vectorize(m, a.px, Hp)
            if g.is_empty:
                continue
            bodies[c].append((g, z0, tops[l]))
            geoms.append((cols[c], g))
        svg_sheet(os.path.join(a.out, f"sheet_{l + 1:02d}.svg"), geoms, W_mm, H_mm)
        sheets_svg.append(f"sheet_{l + 1:02d}.svg")

    # previews: decomposition, layers, depth
    pal = np.array([Q.hex2rgb(c)[::-1] for c in cols], np.uint8)
    flat = pal[VCOL]
    edge = np.zeros((Hp, Wp), bool)
    edge[:-1] |= own[:-1] != own[1:]; edge[:, :-1] |= own[:, :-1] != own[:, 1:]
    flat_e = flat.copy(); flat_e[edge] = (flat_e[edge] * 0.55).astype(np.uint8)
    rng = np.random.default_rng(0); ic = rng.integers(40, 255, (len(inst), 3)).astype(np.uint8)
    seg = ic[own]; seg[edge] = 0
    lay_vis = cv2.applyColorMap((LAYER * (255 // max(1, K - 1))).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    dep = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(a.out, "decomposition.png"), np.hstack([img, seg, dep, lay_vis, flat_e]))
    tiles = []
    for l in range(K):
        t = np.full((Hp, Wp, 3), 235, np.uint8)
        reg = LAYER >= l
        t[reg] = (0.35 * flat[reg] + 0.65 * 200).astype(np.uint8)
        for e in inst:
            if e["layer"] == l:
                t[e["amodal"]] = pal[e["col"]]
        cv2.putText(t, f"layer {l + 1}  z<={tops[l]:.1f}mm", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(os.path.join(a.out, "layers.png"), np.vstack(rows))

    # loss vs the photo (top view = visible colours)
    from loss import image_loss
    L = image_loss(flat, cv2.resize(img0, (Wp, Hp), interpolation=cv2.INTER_AREA), a.px)
    print("loss:", L)

    # STL / 3MF / slice
    import trimesh
    parts, names, hexes = [], [], []
    for c in range(n):
        if not bodies[c]:
            continue
        ms = [Q.extrude(g, z0, z1) for g, z0, z1 in bodies[c]]
        ms = [m for m in ms if m is not None]
        parts.append(trimesh.util.concatenate(ms)); names.append(f"color{c + 1}_{cols[c][1:]}"); hexes.append(cols[c])
    for m, nm in zip(parts, names):
        m.export(os.path.join(a.out, f"{nm}.stl"))
    ext = list(range(1, len(parts) + 1))
    tmf = os.path.join(a.out, "layers.3mf")
    Q.write_bambu_3mf(tmf, parts, names, ext, project_settings=Q.project_settings(hexes, a.layer_h) if os.path.exists(Q.BAMBU) else None)
    info = dict(caption=cap, prompts=prompts, instances=len(inst), layers=K, tops=tops, colors=cols,
                per_layer=[int(sum(e["layer"] == l for e in inst)) for l in range(K)],
                labels={lb: int(sum(e["label"] == lb for e in inst)) for lb in sorted({e["label"] for e in inst})},
                loss=L, sheets=sheets_svg, args=vars(a))
    if a.slice:
        rc, res = Q.slice_bambu(tmf, os.path.join(a.out, "slice"), len(hexes), hexes, a.layer_h)
        info["slice"] = dict(rc=rc, result=res.get("error_string"))
        gdir = os.path.join(a.out, "slice")
        gc = [f for f in os.listdir(gdir) if f.endswith(".gcode")]
        if gc:
            for line in open(os.path.join(gdir, gc[0])):
                if line.startswith("; ") and any(k in line for k in ("model printing time", "total layer number", "total filament weight")):
                    info["slice"][line[2:].split(":")[0].split("[")[0].strip()] = line.split(":", 1)[1].strip()
                if line.startswith("; CONFIG_BLOCK_START"):
                    break
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k != "args"}, indent=1, default=float))


if __name__ == "__main__":
    main()
