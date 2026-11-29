# -*- coding: utf-8 -*-
"""Whole-image 2-class IR segmentation data for the V1 segmenter (class 0 solar_panel, class 1 hotspot).

Train IR images (train + val splits of work/splits.json) with their GT labels only; no test image, no pseudo
label, so V1 is independent of the hotspot classifiers. Used by the gray_v1 post-processing rule
(src/postprocess.py). Images are hard links (as prep_yolo.py does). Same data as
analysis/2026-11-02/prep_yolo_2c.py (work/yolo_IR2c), which trained the shipped weights.

    python prep_yolo_2c.py      # -> work/yolo_IR2c/{images,labels}/{train,val}, work/yolo_IR2c/data_full.yaml
"""
import json
import os
import shutil

from PIL import Image

from common import WORK, image_path, load_shapes

CLS = {"solar_panel": 0, "hotspot": 1}
BASE = os.path.join(WORK, "yolo_IR2c")


def link(src, dst):
    if not os.path.exists(dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def line(c, pts, W, H):
    return "%d " % c + " ".join("%.6f %.6f" % (min(max(x / W, 0), 1), min(max(y / H, 0), 1)) for x, y in pts)


def main():
    splits = json.load(open(os.path.join(WORK, "splits.json"), encoding="utf-8"))
    n = 0
    for sp in ("train", "val"):
        os.makedirs(os.path.join(BASE, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(BASE, "labels", sp), exist_ok=True)
        for name in splits[sp]:
            src = image_path("train", "IR", name)
            link(src, os.path.join(BASE, "images", sp, name + ".jpg"))
            W, H = Image.open(src).size
            lines = [line(CLS[s["label"]], s["points"], W, H) for s in load_shapes("IR", name) if len(s["points"]) >= 3]
            open(os.path.join(BASE, "labels", sp, name + ".txt"), "w").write("\n".join(lines) + "\n")
            n += 1
    d = BASE.replace("\\", "/")
    open(os.path.join(BASE, "data_full.yaml"), "w").write(
        "path: %s\ntrain: [images/train, images/val]\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n" % d)
    print("V1 data: %d train IR images -> %s" % (n, os.path.relpath(BASE, os.path.dirname(WORK))))


if __name__ == "__main__":
    main()
