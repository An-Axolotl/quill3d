"""QuillViT: a DINOv2 vision transformer that segments an image into quilling elements.

Heads (dense, per pixel):
  cls(7)   region / petal / flower centre / teardrop / eye / coil / stem
  edge(1)  outlines between parts (incl. petal dividers, region dividers)
  ang(2)   strip direction (cos 2t, sin 2t)  -> texture of the quilled strips
  heat(1)  instance centre heatmap, off(2) offset to own centre  -> instances
  depth(1) stacking order, flogR(1) + frot(2) flower radius and 5-fold rotation  -> exact parametric blossoms

train:  python vitseg.py train --out models/quillvit --iters 20000
infer:  python vitseg.py infer image.jpg --ckpt models/quillvit/last.pt --out seg.png
"""
import argparse, math, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 392
NOUT = 7 + 1 + 2 + 1 + 2 + 1 + 1 + 2
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------- data ----------------
class SynthDS(torch.utils.data.IterableDataset):
    def __init__(self, seed0=0):
        self.seed0 = seed0

    def __iter__(self):
        from synth import render
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        k = 0
        while True:
            k += 1
            img, L = render(S, seed=(self.seed0, wid, k))
            x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float() / 255
            a = L["ang"]
            y = dict(cls=torch.from_numpy(L["cls"].astype(np.int64)),
                     edge=torch.from_numpy(L["edge"].astype(np.float32)),
                     ang=torch.from_numpy(np.stack([np.cos(2 * a), np.sin(2 * a)]).astype(np.float32)),
                     angw=torch.from_numpy(L["angw"].astype(np.float32)),
                     heat=torch.from_numpy(L["heat"]), off=torch.from_numpy(L["off"] / 32.0),
                     depth=torch.from_numpy(L["depth"]), fmask=torch.from_numpy(L["fmask"].astype(np.float32)),
                     flogR=torch.from_numpy(L["flogR"]), frot=torch.from_numpy(L["frot"]),
                     thing=torch.from_numpy((L["inst"] > 0).astype(np.float32)))
            yield x, y


# ---------------- model ----------------
def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.GroupNorm(8, o), nn.GELU())


class QuillViT(nn.Module):
    def __init__(self, backbone="facebook/dinov2-base", layers=(3, 6, 9, 12), D=192):
        super().__init__()
        from transformers import Dinov2Model
        self.vit = Dinov2Model.from_pretrained(backbone)
        hd = self.vit.config.hidden_size
        self.layers = layers
        self.proj = nn.ModuleList([nn.Conv2d(hd, D, 1) for _ in layers])
        self.fuse14 = cbr(D, D)
        self.stem2 = nn.Sequential(cbr(3, 48, 2), cbr(48, 48))        # 1/2
        self.stem4 = nn.Sequential(cbr(48, 96, 2), cbr(96, 96))       # 1/4
        self.up4 = nn.Sequential(cbr(D + 96, D), cbr(D, D))
        self.up2 = nn.Sequential(cbr(D + 48, 128), cbr(128, 128))
        self.head = nn.Conv2d(128, NOUT, 1)

    def forward(self, x):
        B, _, H, W = x.shape
        xn = (x - MEAN.to(x)) / STD.to(x)
        out = self.vit(pixel_values=xn, output_hidden_states=True)
        hs = out.hidden_states
        h, w = H // 14, W // 14
        f = 0
        for l, p in zip(self.layers, self.proj):
            t = hs[l][:, 1:, :].transpose(1, 2).reshape(B, -1, h, w)
            f = f + p(t)
        f = self.fuse14(f)
        s2 = self.stem2(xn); s4 = self.stem4(s2)
        f = F.interpolate(f, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        f = self.up4(torch.cat([f, s4], 1))
        f = F.interpolate(f, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        f = self.up2(torch.cat([f, s2], 1))
        o = self.head(f)
        return F.interpolate(o, size=(H, W), mode="bilinear", align_corners=False)


def split(o):
    i = 0
    d = {}
    for k, n in [("cls", 7), ("edge", 1), ("ang", 2), ("heat", 1), ("off", 2), ("depth", 1), ("flogR", 1), ("frot", 2)]:
        d[k] = o[:, i:i + n]; i += n
    return d


CLS_W = torch.tensor([0.4, 1.5, 2.0, 2.0, 2.0, 2.0, 1.5])


def losses(o, y):
    p = split(o)
    L = {}
    L["cls"] = F.cross_entropy(p["cls"], y["cls"], weight=CLS_W.to(o))
    e = p["edge"][:, 0]
    pe = torch.sigmoid(e)
    L["edge"] = F.binary_cross_entropy_with_logits(e, y["edge"], pos_weight=torch.tensor(4.0, device=o.device)) + \
        (1 - (2 * (pe * y["edge"]).sum((1, 2)) + 1) / (pe.sum((1, 2)) + y["edge"].sum((1, 2)) + 1)).mean()
    w = y["angw"]
    L["ang"] = ((p["ang"] - y["ang"]) ** 2).sum(1).mul(w).sum() / (w.sum() + 1)
    L["heat"] = 50 * F.mse_loss(torch.sigmoid(p["heat"][:, 0]), y["heat"])
    t = y["thing"]
    L["off"] = (F.smooth_l1_loss(p["off"], y["off"], reduction="none").sum(1) * t).sum() / (t.sum() + 1)
    L["depth"] = F.l1_loss(torch.sigmoid(p["depth"][:, 0]), y["depth"])
    fm = y["fmask"]
    L["flogR"] = (F.smooth_l1_loss(p["flogR"][:, 0], y["flogR"], reduction="none") * fm).sum() / (fm.sum() + 1)
    L["frot"] = (((p["frot"] - y["frot"]) ** 2).sum(1) * fm).sum() / (fm.sum() + 1)
    return L


def train(a):
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    model = QuillViT(a.backbone).to(dev)
    vit_p = list(model.vit.parameters())
    ids = {id(q) for q in vit_p}
    rest = [q for q in model.parameters() if id(q) not in ids]
    opt = torch.optim.AdamW([{"params": vit_p, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.1, a.lr], total_steps=a.iters, pct_start=0.05)
    dl = torch.utils.data.DataLoader(SynthDS(a.seed), batch_size=a.bs, num_workers=a.workers, pin_memory=True,
                                     persistent_workers=True, prefetch_factor=4)
    it = 0
    if a.resume and os.path.exists(os.path.join(a.out, "last.pt")):
        ck = torch.load(os.path.join(a.out, "last.pt"), map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); it = ck["it"]
    t0 = time.time()
    run = {}
    log = open(os.path.join(a.out, "train.log"), "a")
    for x, y in dl:
        x = x.to(dev, non_blocking=True)
        y = {k: v.to(dev, non_blocking=True) for k, v in y.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        L = losses(o.float(), y)
        tot = sum(L.values())
        opt.zero_grad(set_to_none=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        it += 1
        for k, v in L.items():
            run[k] = 0.98 * run.get(k, v.item()) + 0.02 * v.item()
        if it % 50 == 0:
            msg = f"it {it} {time.time() - t0:.0f}s tot {sum(run.values()):.3f} " + " ".join(f"{k} {v:.3f}" for k, v in run.items())
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if it % 1000 == 0 or it == a.iters:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it,
                            backbone=a.backbone), os.path.join(a.out, "last.pt"))
            if a.val_image:
                model.eval()
                vis = visualize(model, cv2.imread(a.val_image), a.val_scale)
                cv2.imwrite(os.path.join(a.out, f"val_{it:06d}.jpg"), vis)
                model.train()
        if it >= a.iters:
            break


# ---------------- inference ----------------
def load(ckpt, dev="cuda"):
    ck = torch.load(ckpt, map_location="cpu")
    m = QuillViT(ck.get("backbone", "facebook/dinov2-base"))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


@torch.no_grad()
def predict(model, img_bgr, scale=1.0, tile=S, overlap=0.33):
    """sliding-window dense prediction at `scale`; returns dict of numpy maps at the scaled size."""
    dev = next(model.parameters()).device
    im = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    H, W = im.shape[:2]
    Hp, Wp = max(H, tile), max(W, tile)
    pad = cv2.copyMakeBorder(im, 0, Hp - H, 0, Wp - W, cv2.BORDER_REFLECT)
    x = torch.from_numpy(pad[..., ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(dev)
    acc = torch.zeros(1, NOUT, Hp, Wp, device=dev); cnt = torch.zeros(1, 1, Hp, Wp, device=dev)
    st = int(tile * (1 - overlap))
    ys = list(range(0, Hp - tile + 1, st)); xs = list(range(0, Wp - tile + 1, st))
    if ys[-1] != Hp - tile: ys.append(Hp - tile)
    if xs[-1] != Wp - tile: xs.append(Wp - tile)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, tile, device=dev), torch.linspace(-1, 1, tile, device=dev), indexing="ij")
    wwin = (1 - 0.9 * yy.abs() ** 4) * (1 - 0.9 * xx.abs() ** 4)
    for y0 in ys:
        for x0 in xs:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x[..., y0:y0 + tile, x0:x0 + tile]).float()
            # offsets are tile-local vectors: fine to average
            acc[..., y0:y0 + tile, x0:x0 + tile] += o * wwin
            cnt[..., y0:y0 + tile, x0:x0 + tile] += wwin
    o = (acc / cnt)[..., :H, :W]
    p = split(o)
    out = dict(prob=torch.softmax(p["cls"], 1)[0].cpu().numpy(), edge=torch.sigmoid(p["edge"][0, 0]).cpu().numpy(),
               ang=0.5 * torch.atan2(p["ang"][0, 1], p["ang"][0, 0]).cpu().numpy(),
               angc=torch.hypot(p["ang"][0, 0], p["ang"][0, 1]).cpu().numpy(),
               heat=torch.sigmoid(p["heat"][0, 0]).cpu().numpy(), off=(p["off"][0] * 32).cpu().numpy(),
               depth=torch.sigmoid(p["depth"][0, 0]).cpu().numpy(), R=torch.exp(p["flogR"][0, 0]).cpu().numpy(),
               rot5=torch.atan2(p["frot"][0, 1], p["frot"][0, 0]).cpu().numpy(), rotc=p["frot"][0].cpu().numpy())
    out["cls"] = out["prob"].argmax(0)
    out["img"] = im
    return out


def instances(pr, heat_thr=0.25, nms=5):
    """centre peaks + offset votes -> instance map; flowers -> exact parametric (cx, cy, R, rot)."""
    heat = pr["heat"]
    mx = cv2.dilate(heat, np.ones((2 * nms + 1,) * 2, np.float32))
    py, px = np.nonzero((heat >= mx) & (heat > heat_thr))
    cls = pr["cls"]
    thing = (cls >= 1) & (cls <= 5)
    H, W = cls.shape
    inst = np.zeros((H, W), np.int32)
    els = []
    if len(py) == 0:
        return inst, els
    yy, xx = np.nonzero(thing)
    vx = xx + pr["off"][0, yy, xx]; vy = yy + pr["off"][1, yy, xx]
    C = np.stack([px, py], 1).astype(np.float32)
    # nearest centre to each vote (chunked)
    lab = np.empty(len(yy), np.int64); dmin = np.empty(len(yy), np.float32)
    for s in range(0, len(yy), 200000):
        d = (vx[s:s + 200000, None] - C[None, :, 0]) ** 2 + (vy[s:s + 200000, None] - C[None, :, 1]) ** 2
        lab[s:s + 200000] = d.argmin(1); dmin[s:s + 200000] = np.sqrt(d.min(1))
    ok = dmin < np.maximum(6, 0.5 * np.sqrt(np.bincount(lab, minlength=len(C))[lab] / math.pi))
    inst[yy[ok], xx[ok]] = lab[ok] + 1
    for k in range(len(C)):
        m = inst == k + 1
        n = m.sum()
        if n < 6:
            inst[m] = 0
            continue
        cc = np.bincount(cls[m], minlength=7)
        c = int(cc[1:6].argmax() + 1)
        e = dict(id=k + 1, cls=c, cx=float(px[k]), cy=float(py[k]), area=int(n), depth=float(pr["depth"][m].mean()),
                 score=float(heat[py[k], px[k]]))
        if c in (1, 2):
            R = float(np.median(pr["R"][m]))
            rc = pr["rotc"][:, m].mean(1)
            e.update(cls=1, R=R, rot=float(math.atan2(rc[1], rc[0]) / 5))
        else:
            ys_, xs_ = np.nonzero(m)
            e["ang"] = float(0.5 * math.atan2(2 * np.cov(xs_, ys_)[0, 1], np.var(xs_) - np.var(ys_))) if n > 3 else 0.0
        els.append(e)
    return inst, els


def labelmap(pr, inst, els, min_px=12):
    """parts for quill_parts: thing instances, stem components, regions split by the outline map."""
    cls = pr["cls"]
    H, W = cls.shape
    P = np.zeros((H, W), np.int32)
    nxt = 1
    for e in els:
        P[inst == e["id"]] = nxt; e["part"] = nxt; nxt += 1
    stem = (cls == 6) & (P == 0)
    n, cc = cv2.connectedComponents(stem.astype(np.uint8), connectivity=8)
    P[stem] = cc[stem] + nxt - 1; nxt += n - 1
    reg = (P == 0) & (pr["edge"] < 0.5)
    n, cc = cv2.connectedComponents(reg.astype(np.uint8), connectivity=4)
    P[reg] = cc[reg] + nxt - 1; nxt += n - 1
    # fill outline pixels / dropped thing pixels with the nearest labelled part
    hole = P == 0
    if hole.any():
        _, idx = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(~hole)
        lut = np.zeros(idx.max() + 1, np.int32)
        lut[idx[~hole]] = P[~hole]
        P[hole] = lut[idx[hole]]
    # merge tiny region/stem crumbs into their neighbour
    area = np.bincount(P.ravel())
    thing_parts = {e["part"] for e in els}
    small = np.array([(area[k] < min_px and k not in thing_parts) for k in range(len(area))])
    hole = small[P]
    if hole.any() and (~hole).any():
        _, idx = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(idx.max() + 1, np.int32)
        lut[idx[~hole]] = P[~hole]
        P[hole] = lut[idx[hole]]
    _, P = np.unique(P, return_inverse=True)
    return P.reshape(H, W).astype(np.int32)


def vit_segment(img_bgr, ckpt, scale=2.0, cache=None, out_png=None):
    """-> (labelmap at the image's size, flowers [dict cx, cy, R, rot, depth] in image pixels)"""
    import json
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["P"], json.loads(str(z["F"]))
    m = load(ckpt)
    pr = predict(m, img_bgr, scale)
    inst, els = instances(pr)
    P = labelmap(pr, inst, els)
    h0, w0 = img_bgr.shape[:2]
    P0 = cv2.resize(P.astype(np.float32), (w0, h0), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    FL = [dict(cx=e["cx"] / scale, cy=e["cy"] / scale, R=e["R"] / scale, rot=e["rot"], depth=e["depth"])
          for e in els if e["cls"] == 1]
    if out_png:
        cv2.imwrite(out_png, visualize(m, img_bgr, scale, pr=pr))
    if cache:
        np.savez_compressed(cache, P=P0, F=json.dumps(FL))
    del m
    torch.cuda.empty_cache()
    return P0, FL


PAL = np.array([(200, 200, 200), (180, 120, 255), (0, 200, 255), (60, 160, 60), (160, 220, 60), (255, 120, 0), (40, 40, 40)], np.uint8)


def visualize(model, img, scale=1.0, pr=None):
    from flowers import flower_outline
    pr = pr or predict(model, img, scale)
    inst, els = instances(pr)
    im = pr["img"]
    c = PAL[pr["cls"]].copy()
    c[pr["edge"] > 0.5] = 0
    ex = im.copy()
    for e in els:
        if e["cls"] == 1:
            pts = np.round(flower_outline(e["cx"], e["cy"], e["R"], e["rot"])).astype(np.int32)
            cv2.polylines(ex, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(ex, (int(e["cx"]), int(e["cy"])), max(1, int(0.2 * e["R"])), (0, 200, 255), -1)
        else:
            cnts, _ = cv2.findContours((inst == e["id"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ex, cnts, -1, tuple(int(v) for v in PAL[e["cls"]]), 1)
    a = pr["ang"]
    hsv = np.stack([((a % math.pi) / math.pi * 179), np.full_like(a, 200), np.clip(pr["angc"], 0, 1) * 255], -1).astype(np.uint8)
    o = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    top = np.hstack([im, c]); bot = np.hstack([ex, o])
    return np.vstack([top, bot])


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    t = sp.add_parser("train")
    t.add_argument("--out", default="models/quillvit")
    t.add_argument("--backbone", default="facebook/dinov2-base")
    t.add_argument("--iters", type=int, default=20000)
    t.add_argument("--bs", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--workers", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--val-image", default="examples/inputs/ex4.jpg")
    t.add_argument("--val-scale", type=float, default=1.0)
    i = sp.add_parser("infer")
    i.add_argument("image")
    i.add_argument("--ckpt", default="models/quillvit/last.pt")
    i.add_argument("--scale", type=float, default=1.0)
    i.add_argument("--out", default="vit_seg.png")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "infer":
        m = load(a.ckpt)
        cv2.imwrite(a.out, visualize(m, cv2.imread(a.image), a.scale))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
