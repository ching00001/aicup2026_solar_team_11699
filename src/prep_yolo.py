# -*- coding: utf-8 -*-
"""Build single-class ("panel") YOLO-seg datasets for EO and IR.

Every GT polygon (solar_panel / crack / hotspot) becomes class 0: the detector
only localizes panels, and the crop classifier decides normal vs anomaly.
Images are hard-linked (falls back to copy) into work/yolo_<MOD>/images/<split>.
"""
import json
import os
import shutil

from common import WORK, image_path, load_shapes
from PIL import Image


def link(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)
    for mod in ("EO", "IR"):
        base = os.path.join(WORK, "yolo_" + mod)
        for split in ("train", "val"):
            os.makedirs(os.path.join(base, "images", split), exist_ok=True)
            os.makedirs(os.path.join(base, "labels", split), exist_ok=True)
            for n in splits[split]:
                src = image_path("train", mod, n)
                link(src, os.path.join(base, "images", split, n + ".jpg"))
                W, H = Image.open(src).size
                lines = []
                for s in load_shapes(mod, n):
                    pts = s["points"]
                    if len(pts) < 3:
                        continue
                    coords = []
                    for x, y in pts:
                        coords += ["{:.6f}".format(min(max(x / W, 0), 1)), "{:.6f}".format(min(max(y / H, 0), 1))]
                    lines.append("0 " + " ".join(coords))
                with open(os.path.join(base, "labels", split, n + ".txt"), "w") as f:
                    f.write("\n".join(lines) + "\n")
        with open(os.path.join(base, "data.yaml"), "w") as f:
            f.write("path: {}\ntrain: images/train\nval: images/val\nnames:\n  0: panel\n".format(base.replace("\\", "/")))
        # train_yolo.py --full: train on train+val (val is then only a sanity check)
        with open(os.path.join(base, "data_full.yaml"), "w") as f:
            f.write("path: {}\ntrain: [images/train, images/val]\nval: images/val\nnames:\n  0: panel\n".format(
                base.replace("\\", "/")))
        print(mod, "done:", base)


if __name__ == "__main__":
    main()
