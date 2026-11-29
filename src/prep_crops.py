# -*- coding: utf-8 -*-
"""Cut every GT panel into a padded square crop for the normal/anomaly classifier.

Writes work/<root>/<MOD>/<name>_<idx>.jpg and work/<root>/index.csv (default root: crops).

    python prep_crops.py                                   # pad 0.2, 320 px -> work/crops
    python prep_crops.py --pad 0.5 --root crops_ctx --mods IR   # context crops (neighbouring panels visible)
"""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2

from common import ANOMALY, WORK, crop_quad, image_path, imread_rgb, load_shapes

CROP_PAD = 0.2
CROP_SIZE = 320


def do_image(args, pad=CROP_PAD, size=CROP_SIZE, root="crops"):
    mod, name, split = args
    img = imread_rgb(image_path("train", mod, name))
    rows = []
    for i, s in enumerate(load_shapes(mod, name)):
        if len(s["points"]) < 3:
            continue
        c = crop_quad(img, s["points"], pad=pad, out=size)
        rel = os.path.join(mod, "{}_{:03d}.jpg".format(name, i))
        cv2.imwrite(os.path.join(WORK, root, rel), cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append([rel, mod, name, split, int(s["label"] == ANOMALY[mod])])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=float, default=CROP_PAD, help="relative padding around the panel on each side")
    ap.add_argument("--size", type=int, default=CROP_SIZE)
    ap.add_argument("--root", default="crops", help="output folder under work/")
    ap.add_argument("--mods", nargs="+", default=["EO", "IR"])
    args = ap.parse_args()
    with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)
    jobs = []
    for mod in args.mods:
        os.makedirs(os.path.join(WORK, args.root, mod), exist_ok=True)
        for split in ("train", "val"):
            jobs += [(mod, n, split) for n in splits[split]]
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(partial(do_image, pad=args.pad, size=args.size, root=args.root), jobs):
            rows += r
    with open(os.path.join(WORK, args.root, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "mod", "name", "split", "label"])
        w.writerows(rows)
    print("crops:", len(rows), "anomalies:", sum(r[4] for r in rows))


if __name__ == "__main__":
    main()
