# Quill3d: Turn 2D photos to 3D-printed Paper Quilling

Quill3d turns an image into a multi-colour **printed-quilling relief** and slices it for a Bambu Lab P1S with AMS. Each colour region becomes upright 0.4 mm "paper strips": a black outline, then swirls packed inside it that follow the region's shape, standing on a thin backing plate.

<p align="center"><img src="docs/img/bonsai_process.gif" width="460" alt="bonsai: photo → cut-out → parts → depth → layers → colours → strips → layer-by-layer print preview"></p>

## Results 

| | |
|---|---|
| **Rat** (diffusion-generated line art from SDXL-Turbo, 2 colours) | <img src="docs/img/rat.jpg" width="560"> |
| **Banana** (3 colours) | <img src="docs/img/banana.jpg" width="560"> |
| **Sunflowers**, Van Gogh, 1888, public domain (4 colours) | <img src="docs/img/sunflowers.jpg" width="420"> |
| **Great Wave** (4 colours, boats + Fuji kept as objects) | <img src="docs/img/wave.jpg" width="560"> |
| **Bonsai** (photo → first run → final print in Bambu Studio) | <img src="docs/img/bonsai.jpg" width="560"> |

Final bonsai: 153 × 203 × 11.8 mm, 4 filaments (black PLA, PLA Wood "Black Walnut", green PLA, white PLA), 156 g, 10 h 32 min on a P1S.

## How it works

1. **Cut-out** (optional, `extract_fg.py`). SAM 3 text prompts (e.g. "bonsai tree, bonsai pot") keep the subject and drop the background.
2. **Scene decomposition** (`layers3d.py`):
   - **Parts:** Florence-2 captions the image and grounds the nouns it finds as boxes. SAM 3 then segments each box, and `--thing-prompts` adds small repeated objects such as blossoms, boats or a mountain.
   - **Depth:** Depth Anything V2 estimates depth, and an occlusion graph orders the parts into stacked layers.
   - **Output:** everything is saved to `decomp.npz`.
3. **Colours** (`quill_parts.py`):
   - **Matching:** each part takes its majority colour, matched with CIEDE2000 to the filaments you own (`--print-palette`) or to your AMS slots (`--ams`).
   - **Clean-up:** small colour islands merge into their neighbours, and dark lines become solid "ink".
   - **Outlines:** a black outline wraps the object and separates the coloured parts.
4. **Quilling geometry.** The regions are split into cells that follow the image's flow. Each cell gets a continuous swirl that keeps the cell's shape, with a 0.42 mm wall and turns at least 0.12 mm apart, so the slicer prints each turn as one line. Narrow cells get coils or vein strips instead.
   - **Height:** each depth layer sits 0.6 mm above the one behind it, and back layers continue under front ones.
   - **Support:** anything that would float is filled down to the plate.
   - **Merging:** each colour is merged into one watertight (manifold) solid.
5. **Slicing** (`quill.py`). The Bambu Studio CLI slices a 3MF containing one part per filament for the P1S.
   - Per-object settings (Arachne walls, thin-wall detection, no brim) are written into the 3MF. Bambu Studio then keeps them when you open the file, rather than reverting to its defaults and breaking up the thin strips.
   - PLA Wood gets its own Bambu filament preset, including its temperatures.

Outputs in the run folder:
- `preview.png`: top view of the strips.
- `compare.png`: the photo next to the colour plan and the strip heights.
- `quilling.3mf`: open this in Bambu Studio.
- `slice/plate_1.gcode`: the sliced print.
- `info.json`: the parameters used.

## Usage

```bash
# 1. optional cut-out (+ 40 px white margin for the outline)
python extract_fg.py bonsai.jpg bonsai_fg.png --keep "bonsai tree,bonsai pot,round tray,white gravel" --hull "bonsai pot" --pad 40
# 2. scene decomposition
python layers3d.py bonsai_fg.png work/bonsai_l3 --width 157 --colors 4 --slice 0 \
    --thing-prompts "cherry blossoms,branch,white gravel,sand,bonsai pot"
# 3. quilling relief + slice, mapped to the AMS slots (slot 1..4)
python quill_parts.py bonsai_fg.png work/bonsai --width 157 --colors 4 \
    --parts-npz work/bonsai_l3/decomp.npz --npz-color-own 0 --backing silhouette \
    --print-palette "#ffffff,#00ae42,#4f3f24,#000000" \
    --ams "#000000,#4f3f24,#00ae42,#ffffff" --ams-type "pla,wood,pla,pla" \
    --thing-colors "cherry blossoms=#00ae42,branch=#4f3f24,sand=#ffffff"
```
Line art needs only `python quill_parts.py drawing.png out/ --colors 2`, and the other defaults suit most images. `python quill_parts.py -h` lists every option.

## Changing colours

Colours are set per object, with no re-segmentation:

| Option | What it does |
|---|---|
| `--print-palette` | the filaments available |
| `--thing-colors "label=colour,..."` | colour of each prompted object |
| `--region-color "mask.png=colour:dark\|light\|all"` | recolour inside a mask |
| `--recolor "x,y,r=colour"` | spot fix at a position, in mm |
| `--colors N` | number of filaments, 1–16; more than 4 needs a second AMS or manual swaps |
| `--bg-major 0.6` | a solid background keeps its own colour if one colour covers more than this share of it, else the lightest colour |

<p align="center"><img src="docs/img/bonsai_colors.jpg" width="820"></p>

| Variant | Colour options |
|---|---|
| Pink blossoms, black trunk (first run) | `--print-palette "white,sakura pink,brown,black" --thing-colors "sand=brown"` |
| Green leaves, walnut trunk | `--print-palette "#ffffff,#00ae42,#4f3f24,#000000" --thing-colors "cherry blossoms=#00ae42,branch=#4f3f24,sand=#ffffff" --region-color "tree_mask.png=#4f3f24:dark;bowl_inside_mask.png=#ffffff:all"` |
| Yellow leaves | same as green, with `#fec600` in place of `#00ae42` |

For a new filament, add its colour to `--print-palette` and to `--ams` in its slot position. `--ams-type` takes `pla` or `wood`.

## 3D-printing notes

- **Strips:** each strip is one 0.42 mm extrusion line. Swirl turns are kept ≥ 0.12 mm apart, so Arachne prints them as separate lines instead of zig-zag gap fill.
- **Checking the G-code:** `tools/gcode_layers.py` renders the sliced G-code layer by layer, and was used for the GIF. Use it to confirm each coil prints as one continuous run.
- **AMS:** before sending, check that the AMS slots in Bambu Studio's **Device** tab show the right material.
  - A slot shown as "?" or as the wrong type, for example a re-used RFID spool, makes the slicer map filaments to other slots.
  - Set the slot by hand, with *AMS settings → Insertion update* off, then confirm the 1→A1 … 4→A4 mapping in the send dialog.
- **Time:** print time is mostly filament changes, about 145 on the bonsai.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
- **GPU:** a CUDA GPU is needed for the models. Slicing runs Bambu Studio headless through `xvfb-run`.
- **Slicer:** install the [Bambu Studio](https://github.com/bambulab/BambuStudio/releases) AppImage. Extract it with `--appimage-extract`, then point `BAMBU_STUDIO` at its `AppRun` (default `~/bambu/squashfs-root/AppRun`). The P1S presets are in `presets/`.
- **Model weights:** Florence-2 (`florence-community/Florence-2-large`) and Depth Anything V2 (`depth-anything/Depth-Anything-V2-Large-hf`) download automatically from Hugging Face.

### SAM 3 access
SAM 3 is a **gated** model, so it is not included in this repository. To use it:
1. Request access at <https://huggingface.co/facebook/sam3>. Approval is usually quick.
2. Log in on the machine: `hf auth login`, using a token with read access.
3. Run as normal. `transformers` downloads `facebook/sam3` on first use.

## Files

| File | Role |
|---|---|
| `extract_fg.py` | background removal with SAM 3 text prompts |
| `layers3d.py` | Florence-2 + SAM 3 + Depth Anything V2 → parts, depth layers, `decomp.npz` |
| `quill_parts.py` | colours, outlines, swirl cells, printable geometry, 3MF + slicing |
| `quill.py` | shared geometry, palette matching, Bambu presets and CLI slicing |
| `parts.py`, `vitseg.py`, `synth.py` | SAM wrappers; optional ViT segmenter trained on synthetic quilling |
| `loss.py` | image-vs-render loss (ΔE, SSIM, edges) |
| `tools/gcode_layers.py`, `tools/process_gif.py` | layer-by-layer G-code render and the process GIF |
