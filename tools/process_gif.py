"""Build the README process GIF: input -> cut-out -> scene parts -> depth -> layers -> colours ->
heights -> strips -> print preview (layer by layer, from the sliced G-code).

    python tools/process_gif.py --photo examples/inputs/pinb8.jpg --fg examples/inputs/pinb8_fg_pad.png \
        --decomp work/bonsai_l3pad --run work/bonsai_final --layers frames/ --out docs/img/bonsai_process.gif
(--layers = output of tools/gcode_layers.py)
"""
import argparse
import glob

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, BAR = 640, 820, 56


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


F1, F2 = font(22), font(15)


def card(im, title, sub="", bg=(255, 255, 255)):
    im = im.convert("RGB")
    s = min(W / im.width, (H - BAR) / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    c = Image.new("RGB", (W, H), bg)
    c.paste(im, ((W - im.width) // 2, (H - BAR - im.height) // 2))
    d = ImageDraw.Draw(c)
    d.rectangle([0, H - BAR, W, H], fill=(24, 24, 24))
    d.text((14, H - BAR + 6), title, font=F1, fill=(255, 255, 255))
    if sub:
        d.text((14, H - BAR + 33), sub, font=F2, fill=(190, 190, 190))
    return c


def panels(path, n):
    im = Image.open(path)
    w = im.width / n
    return [im.crop((int(i * w), 0, int((i + 1) * w), im.height)) for i in range(n)]


def strip_caption(im, h=46):
    """preview.png carries a one-line text caption on top"""
    return im.crop((0, h, im.width, im.height))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo"); ap.add_argument("--fg"); ap.add_argument("--decomp"); ap.add_argument("--run")
    ap.add_argument("--layers"); ap.add_argument("--out")
    a = ap.parse_args()
    dec = panels(f"{a.decomp}/decomposition.png", 5)   # input | parts | depth | depth layers | colours
    cmp_ = panels(f"{a.run}/compare.png", 3)            # photo | filament colours | strip heights
    steps = [
        (Image.open(a.photo), "1  Input photo", ""),
        (Image.open(a.fg), "2  Background removed", "SAM 3 text prompts: tree, pot, tray, gravel"),
        (dec[1], "3  Scene parts", "Florence-2 boxes -> SAM 3 masks, + SAM 3 'things' prompts"),
        (dec[2], "4  Depth", "Depth Anything V2"),
        (dec[3], "5  Depth layers", "occlusion order -> stacked decks (0.6 mm each)"),
        (cmp_[1], "6  Filament colours", "CIEDE2000 match to the 4 AMS spools + black outline"),
        (cmp_[2], "7  Strip heights", "per-strip relief, taller = lighter"),
        (strip_caption(Image.open(f"{a.run}/preview.png")), "8  Quilling strips", "outline, swirl cells, coils, flow strips"),
    ]
    frames, durs = [], []
    for im, t, s in steps:
        frames.append(card(im, t, s)); durs.append(1700)
    lay = sorted(glob.glob(f"{a.layers}/layer_*.png"))
    for i, p in enumerate(lay):
        frames.append(card(Image.open(p), "9  Print preview", f"layer {i + 1}/{len(lay)}  (Bambu Studio G-code)", bg=(58, 58, 58)))
        durs.append(110)
    durs[-1] = 3000
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.NONE) if k >= len(steps) else f.quantize(colors=128, method=Image.MEDIANCUT)
         for k, f in enumerate(frames)]
    q[0].save(a.out, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
