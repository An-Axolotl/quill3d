#!/usr/bin/env python3
"""Coordinate-descent search over quill_parts.py settings, minimising the loss vs the original image.

python search.py image.jpg work_dir [--passes 2] [--cache-dir DIR]
Writes work_dir/search.json (every trial) and prints the best args.
Features the user asked for stay on (flowers, non-black dividers); only their style and the free settings are tuned.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, ".venv", "bin", "python")

SPACE = [  # (flag, candidates)
    ("--divider-color", ["brown", "pink"]),
    ("--flower-outline", ["pale", "same"]),
    ("--mix", ["1", "0"]),
    ("--black-L", ["28", "20", "36"]),
    ("--thin-mm", ["2.2", "1.5", "3.0", "0"]),
    ("--blossom-area", [["3", "120"], ["3", "60"], ["3", "250"], ["8", "120"]]),
    ("--blossom-round", ["0.3", "0.15", "0.5"]),
    ("--petal-min-r", ["1.6", "1.2", "2.5"]),
    ("--small-part", ["90", "40", "200"]),
    ("--flow-sep", ["1.6", "1.2", "2.2"]),
    ("--post-max", ["1.5", "0.8", "3.0"]),
    ("--seed", ["0", "1", "2"]),
]


def run(image, out, cfg, cache):
    args = [PY, os.path.join(HERE, "quill_parts.py"), image, out, "--width", "150", "--colors", "4",
            "--cache-dir", cache, "--slice", "0", "--eval-only"]
    for k, v in cfg.items():
        args += [k] + (v if isinstance(v, list) else [v])
    t = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    lf = os.path.join(out, "loss.json")
    if r.returncode != 0 or not os.path.exists(lf):
        print(r.stderr[-800:])
        return None
    L = json.load(open(lf))["loss"]
    os.remove(lf)
    return L, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("work")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--cache-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    cfg = {k: c[0] for k, c in SPACE}
    hist = []
    out = os.path.join(a.work, "trial")
    best = run(a.image, out, cfg, a.cache_dir)
    best_L = best[0]["total"]
    hist.append(dict(cfg=dict(cfg), loss=best[0]))
    print(f"start {best_L:.4f}", flush=True)
    for ps in range(a.passes):
        improved = False
        for k, cands in SPACE:
            for v in cands:
                if v == cfg[k]:
                    continue
                trial = dict(cfg); trial[k] = v
                r = run(a.image, out, trial, a.cache_dir)
                if r is None:
                    print(f"  {k}={v} FAILED", flush=True)
                    continue
                L, dt = r
                hist.append(dict(cfg=dict(trial), loss=L))
                tag = ""
                if L["total"] < best_L - 1e-4:
                    best_L, cfg, improved, tag = L["total"], trial, True, "  <- best"
                print(f"pass {ps} {k}={v}: {L['total']:.4f} (dE {L['color_dE']}, struct {L['structure']:.3f}, edge {L['edge']:.3f}) {dt:.0f}s{tag}", flush=True)
                json.dump(dict(best=cfg, best_loss=best_L, history=hist), open(os.path.join(a.work, "search.json"), "w"), indent=1)
        if not improved:
            break
    print("BEST", best_L, json.dumps(cfg))


if __name__ == "__main__":
    main()
