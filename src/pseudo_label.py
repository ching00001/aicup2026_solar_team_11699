# -*- coding: utf-8 -*-
"""Pseudo-labels on test IR panels for self-training (domain adaptation to unseen scenes).

Uses the current best ensemble scores (raw_test_<tag>.pkl). By default only the
most confident ends are kept and the uncertain middle band is not used:
  positives  top --pos_pal palette panels, top --pos_gray gray panels
  negatives  random --neg_pal palette panels ranked below --neg_pal_rank,
             random --neg_gray gray panels ranked below --neg_gray_rank
  soft       (--soft_pal_end N) palette panels ranked pos_pal..N, labelled with the
             teacher's score; the palette negatives then start below rank N
Fully automatic (no manual labelling). Crops are cut exactly like prep_crops.py.

    python pseudo_label.py --tag dinoFens     # -> work/crops/IR_pseudo/*.jpg + work/crops/pseudo_index.csv
"""
import argparse
import csv
import os
import pickle

import cv2
import numpy as np

from common import TEST_DIR, WORK, crop_quad, imread_rgb
from ir_palette import normalize_ir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dinoFens")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--pos_pal", type=int, default=400)
    ap.add_argument("--pos_gray", type=int, default=50)
    ap.add_argument("--neg_pal", type=int, default=6000)
    ap.add_argument("--neg_pal_rank", type=int, default=3000)
    ap.add_argument("--neg_gray", type=int, default=4000)
    ap.add_argument("--neg_gray_rank", type=int, default=300)
    ap.add_argument("--soft_pal_end", type=int, default=0, help="palette ranks pos_pal..N get the teacher's score as a soft label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_index", default="crops/pseudo_index.csv", help="index file under work/ (one per round)")
    ap.add_argument("--pad", type=float, default=0.2, help="crop padding (prep_crops.py --pad of the training crops)")
    ap.add_argument("--root", default="crops", help="crop folder under work/; crops go to <root>/<sub>")
    ap.add_argument("--sub", default="IR_pseudo", help="crop subfolder; a round with other detections needs its own, "
                    "since crops are named by detection index")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with open(os.path.join(WORK, "raw_test_{}.pkl".format(args.tag)), "rb") as f:
        raw = pickle.load(f)
    items = [(k, i, rec["palette"], d["p_anom"]) for k, rec in raw.items() if "/IR/" in k
             for i, d in enumerate(rec["dets"]) if d["conf"] >= args.conf]
    chosen = []
    for pal, n_pos, n_neg, neg_rank in [(True, args.pos_pal, args.neg_pal, args.neg_pal_rank),
                                        (False, args.pos_gray, args.neg_gray, args.neg_gray_rank)]:
        grp = sorted([it for it in items if it[2] == pal], key=lambda it: -it[3])
        chosen += [(it, 1) for it in grp[:n_pos]]
        soft_end = args.soft_pal_end if pal else 0
        if soft_end:
            soft = grp[n_pos:soft_end]
            chosen += [(it, round(it[3], 4)) for it in soft]
            print("palette: soft {} (score {:.3f} .. {:.3f}, mean {:.3f})".format(
                len(soft), soft[0][3], soft[-1][3], np.mean([it[3] for it in soft])))
        tail = grp[max(neg_rank, soft_end):]
        idx = rng.choice(len(tail), min(n_neg, len(tail)), replace=False)
        chosen += [(tail[j], 0) for j in idx]
        print("{}: pos {} (score >= {:.3f}) | neg {} (score <= {:.3f})".format(
            "palette" if pal else "gray", n_pos, grp[n_pos - 1][3], len(idx), tail[0][3]))

    out_dir = os.path.join(WORK, args.root, args.sub)
    os.makedirs(out_dir, exist_ok=True)
    by_img = {}
    for (k, i, pal, p), y in chosen:
        by_img.setdefault(k, []).append((i, y))
    rows = []
    for k, lst in by_img.items():
        img = normalize_ir(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), k)))
        name = os.path.splitext(os.path.basename(k))[0]
        for i, y in lst:
            c = crop_quad(img, raw[k]["dets"][i]["quad"], pad=args.pad, out=320)
            rel = os.path.join(args.sub, "{}_{:03d}.jpg".format(name, i))
            cv2.imwrite(os.path.join(WORK, args.root, rel), cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append([rel, "IR", name, "pseudo", y])
    with open(os.path.join(WORK, args.out_index), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "mod", "name", "split", "label"])
        w.writerows(rows)
    print("pseudo crops:", len(rows), "positives:", sum(r[4] == 1 for r in rows), "soft:", sum(0 < r[4] < 1 for r in rows))


if __name__ == "__main__":
    main()
