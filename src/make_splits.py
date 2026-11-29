# -*- coding: utf-8 -*-
"""Scene-grouped train/val split.

The training set contains many near-duplicate shots of the same scene, while the
test set is mostly new scenes, so a random split would leak. We link EO images
whose downsampled grayscale correlation exceeds a threshold, take connected
components as scene groups, and hold out whole groups.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from common import WORK, image_path, load_shapes, train_names


def feat(path):
    a = np.asarray(Image.open(path).convert("L").resize((64, 36)), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = train_names()
    F = np.stack([feat(image_path("train", "EO", n)) for n in names])
    S = F @ F.T
    n_groups, comp = connected_components(csr_matrix(S > args.thr), directed=False)
    sizes = np.bincount(comp)
    print("groups: {}, largest: {}, singletons: {}".format(n_groups, sizes.max(), (sizes == 1).sum()))

    # Shuffle groups and fill val until it reaches val_frac of images while keeping
    # anomaly ratios roughly balanced (greedy on anomaly counts).
    has = {n: (any(s["label"] == "crack" for s in load_shapes("EO", n)),
               any(s["label"] == "hotspot" for s in load_shapes("IR", n))) for n in names}
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n_groups)
    target = args.val_frac * len(names)
    tot_c = sum(h[0] for h in has.values())
    tot_h = sum(h[1] for h in has.values())
    val_groups, n_val, c_val, h_val = set(), 0, 0, 0
    for g in order:
        members = [names[i] for i in np.where(comp == g)[0]]
        if len(members) > 0.5 * target:
            continue  # never put a giant scene cluster in val
        gc = sum(has[m][0] for m in members)
        gh = sum(has[m][1] for m in members)
        if n_val + len(members) > target * 1.05:
            continue
        # skip groups that would push anomaly share far beyond the target fraction
        if c_val + gc > 1.3 * args.val_frac * tot_c or h_val + gh > 1.3 * args.val_frac * tot_h:
            continue
        val_groups.add(g)
        n_val += len(members)
        c_val += gc
        h_val += gh
    val = [n for i, n in enumerate(names) if comp[i] in val_groups]
    train = [n for i, n in enumerate(names) if comp[i] not in val_groups]
    print("train {} / val {} | val crack imgs {}/{} | val hotspot imgs {}/{}".format(
        len(train), len(val), c_val, tot_c, h_val, tot_h))
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "splits.json"), "w", encoding="utf-8") as f:
        json.dump({"train": train, "val": val, "group": {n: int(comp[i]) for i, n in enumerate(names)}}, f)


if __name__ == "__main__":
    main()
