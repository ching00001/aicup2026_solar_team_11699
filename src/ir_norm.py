# -*- coding: utf-8 -*-
"""Multi-normalization input for IR panel crops.

Training IR is grayscale replicated into 3 channels. Instead we give the model
three views of the same pixels (cf. Zeitview, arXiv 2503.02128: judge a hot area
against neighbouring panels, and normalize temperatures per image/tile):
  ch0  original gray
  ch1  stretched with percentiles of *all panel pixels in the image*
       (how warm this panel is relative to the rest of the scene)
  ch2  stretched with percentiles of *this panel's own pixels*
       (local contrast: small hot spots stand out, panel-level offset removed)

    python ir_norm.py      # writes work/crops_irnorm/IR/*.jpg + index.csv (same crops as prep_crops)
"""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import WORK, crop_quad, image_path, imread_rgb, load_shapes

MIN_RANGE = 8.0


def _mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(np.asarray(pts, dtype=np.float32)))], 1)
    return m > 0


def ir_multinorm(img_rgb, polys):
    g = img_rgb[..., 0].astype(np.float32)
    shape = g.shape
    masks = [_mask(shape, p) for p in polys if len(p) >= 3]
    union = np.zeros(shape, bool)
    for m in masks:
        union |= m
    px = g[union] if union.sum() >= 50 else g[g > 0] if (g > 0).sum() >= 50 else g.ravel()
    lo, hi = np.percentile(px, [1, 99])
    ch1 = np.clip((g - lo) / max(hi - lo, MIN_RANGE) * 255, 0, 255)
    ch2 = np.zeros_like(g)
    for m in masks:
        v = g[m]
        if len(v) < 10:
            continue
        l, h = np.percentile(v, [2, 99.5])
        ch2[m] = np.clip((v - l) / max(h - l, MIN_RANGE) * 255, 0, 255)
    return np.stack([g, ch1, ch2], -1).astype(np.uint8)


def do_image(args):
    name, split = args
    sh = [s for s in load_shapes("IR", name) if len(s["points"]) >= 3]
    img = ir_multinorm(imread_rgb(image_path("train", "IR", name)), [s["points"] for s in sh])
    rows = []
    for i, s in enumerate(load_shapes("IR", name)):
        if len(s["points"]) < 3:
            continue
        c = crop_quad(img, s["points"], pad=0.2, out=320)
        rel = os.path.join("IR", "{}_{:03d}.jpg".format(name, i))
        cv2.imwrite(os.path.join(WORK, "crops_irnorm", rel), cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append([rel, "IR", name, split, int(s["label"] == "hotspot")])
    return rows


def main():
    with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)
    os.makedirs(os.path.join(WORK, "crops_irnorm", "IR"), exist_ok=True)
    jobs = [(n, sp) for sp in ("train", "val") for n in splits[sp]]
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(do_image, jobs):
            rows += r
    with open(os.path.join(WORK, "crops_irnorm", "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "mod", "name", "split", "label"])
        w.writerows(rows)
    print("crops:", len(rows), "hotspots:", sum(r[4] for r in rows))


if __name__ == "__main__":
    main()
