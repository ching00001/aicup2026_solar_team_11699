# -*- coding: utf-8 -*-
"""Snap predicted panel polygons to the non-black region of the image.

The black background of every image was produced from the GT polygons with
PIL ImageDraw.polygon: on train, rasterizing the GT polygons that way reproduces
the non-black mask exactly (EO pixel IoU 1.000, IR 0.999). So each prediction can be
  * clipped to the non-black mask (parts on black can never be GT), and
  * grown into nearby unclaimed non-black pixels (each pixel goes to the nearest
    predicted panel, at most --grow_EO / --grow_IR px away), which also splits the
    thin gaps between touching panels at their midline.
Predictions that keep less than --min_keep of their area (mostly on black, or
duplicates of another panel) are dropped.

The mask must be moved into the GT coordinate frame before use. 62% of IR GT vertices
are integers, which PIL fills half a pixel wider on every side; EO vertices are
arbitrary floats, and the EO mask sits about half a pixel up-left of the polygons
(isolated train panels, analysis/2026-10-15/recon_calib2.py). Defaults are the best
val setting (analysis/2026-10-15/snap_val3.py, YOLO11s seg, poly shape):
  EO: grow 2, shift +0.5 px, erode 0.5 px   crack 0.9724 -> 0.9792
  IR: grow 1, erode 0.25 px                 hotspot 0.9663 -> 0.9737
  both                                      F1_TIoU 0.9714 -> 0.9788 (solar_panel 0.9756 -> 0.9835)

    python snap.py --sub ../work/submission_segIRm.json --out ../work/submission_snap.json --workers 4
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon

from common import TEST_DIR, cap_vertices, imread_rgb

SUPERSAMPLE = {"EO": 2, "IR": 4}  # raster resolution for the pixel assignment (IR panels are small)
SIMPLIFY_EPS = 0.35  # px, contour simplification before the 100-vertex cap
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def nonblack(img, thr=8):
    return img.max(2) > thr


def to_super(pts, s):
    """original pixel-centre coordinates -> supersampled pixel-centre coordinates (fixed point, shift=4)"""
    return np.int32(np.round(((np.asarray(pts, np.float64) + 0.5) * s - 0.5) * 16))


def snap_image(img, objs, mod, grow=2.0, min_keep=0.3, outer=0, shift=0, thr=8):
    """Work on the bounding box of the non-black pixels and the predictions only (integer offset,
    so the pixel conventions are unchanged); most of every image is black."""
    if not objs:
        return []
    H, W = img.shape[:2]
    ys, xs = np.nonzero(nonblack(img, thr))
    pts = np.concatenate([np.asarray(o["points"], np.float64).reshape(-1, 2) for o in objs])
    pad = int(np.ceil(grow)) + 3
    x0 = max(0, int(np.floor(min(xs.min() if len(xs) else W, pts[:, 0].min()))) - pad)
    y0 = max(0, int(np.floor(min(ys.min() if len(ys) else H, pts[:, 1].min()))) - pad)
    x1 = min(W, int(np.ceil(max(xs.max() if len(xs) else 0, pts[:, 0].max()))) + pad + 1)
    y1 = min(H, int(np.ceil(max(ys.max() if len(ys) else 0, pts[:, 1].max()))) + pad + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return []
    shifted = [dict(o, points=(np.asarray(o["points"], np.float64) - [x0, y0]).tolist()) for o in objs]
    out = _snap(img[y0:y1, x0:x1], shifted, mod, grow, min_keep, outer, shift, thr)
    for o in out:
        o["points"] = [[round(x + x0, 2), round(y + y0, 2)] for x, y in o["points"]]
    return out


def _snap(img, objs, mod, grow, min_keep, outer, shift, thr):
    s = SUPERSAMPLE[mod]
    H, W = img.shape[:2]
    M = cv2.resize(nonblack(img, thr).astype(np.uint8), (W * s, H * s), interpolation=cv2.INTER_NEAREST)
    if shift > 0:  # move the mask right/down by `shift` supersampled px (into the GT frame)
        M = np.pad(M, ((shift, 0), (shift, 0)))[:-shift, :-shift]
    if outer > 0:
        M = cv2.erode(M, CROSS, iterations=outer)
    M = M > 0
    # paint large polygons first so a smaller (more specific) overlapping prediction keeps its pixels
    order = sorted(range(len(objs)), key=lambda i: -cv2.contourArea(np.float32(objs[i]["points"])))
    Hs, Ws = M.shape
    L = np.zeros(M.shape, np.int32)
    area0 = np.zeros(len(objs) + 1)
    for i in order:
        # note: cv2.fillPoly also fills the pixels its edges pass through (~half a supersampled px
        # outside the polygon). Removing that bias is exact for perfect polygons but scored slightly
        # worse on val with real predictions (which tend to be too small), so it is kept.
        q = to_super(objs[i]["points"], s)
        # rasterize inside the polygon's own bounding box only
        bx0, by0 = max(0, int(q[:, 0].min()) // 16 - 1), max(0, int(q[:, 1].min()) // 16 - 1)
        bx1, by1 = min(Ws, int(q[:, 0].max()) // 16 + 2), min(Hs, int(q[:, 1].max()) // 16 + 2)
        if bx1 <= bx0 or by1 <= by0:
            continue
        m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(m, [q - np.int32([bx0 * 16, by0 * 16])], 1, shift=4)
        L[by0:by1, bx0:bx1][m > 0] = i + 1
        area0[i + 1] = m.sum()
    L[~M] = 0
    if grow > 0 and L.any():
        free = L == 0
        dist, (iy, ix) = ndimage.distance_transform_edt(free, return_indices=True)
        fill = M & free & (dist <= grow * s)
        L[fill] = L[iy[fill], ix[fill]]
    out = []
    boxes = ndimage.find_objects(L, max_label=len(objs))
    for i, o in enumerate(objs):
        if boxes[i] is None:
            continue
        sy, sx = boxes[i]
        m = np.pad((L[sy, sx] == i + 1).astype(np.uint8), 1)
        if m.sum() < max(min_keep * area0[i + 1], 1):
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) + [sx.start - 1, sy.start - 1]
        if len(c) < 3:
            continue
        # contour runs through boundary pixel centres: back to original coordinates, then out to the pixel edges
        p = Polygon((c + 0.5) / s - 0.5).buffer(0.5 / s, join_style=2, mitre_limit=2.0)
        if p.geom_type != "Polygon":
            p = max(p.geoms, key=lambda g: g.area)
        simp = cv2.approxPolyDP(np.float32(p.exterior.coords[:-1]).reshape(-1, 1, 2), SIMPLIFY_EPS, True).reshape(-1, 2)
        if len(simp) < 3:
            continue
        out.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in cap_vertices(simp.tolist())]))
    return out


def _job(job):
    key, objs, grow, min_keep, outer, shift = job
    mod = "EO" if "/EO/" in key else "IR"
    return key, snap_image(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)), objs, mod, grow, min_keep,
                           outer, shift)


DEFAULTS = {"EO": {"grow": 2.0, "outer": 1, "shift": 1}, "IR": {"grow": 1.0, "outer": 1, "shift": 0}}


def snap_submission(sub, params=None, min_keep=0.3, mods=("EO", "IR"), workers=1, verbose=True):
    """Snap every image of a submission dict in place; params = {mod: {grow, outer, shift}}."""
    params = {m: dict(DEFAULTS[m], **(params or {}).get(m, {})) for m in DEFAULTS}
    jobs = []
    for key, objs in sub.items():
        mod = "EO" if "/EO/" in key else "IR"
        if mod in mods and objs:
            p = params[mod]
            jobs.append((key, objs, p["grow"], min_keep, p["outer"], p["shift"]))
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_job, jobs, chunksize=8))
    else:
        results = map(_job, jobs)
    n_before = n_after = 0
    for k, (key, new) in enumerate(results):
        n_before += len(sub[key])
        n_after += len(new)
        sub[key] = new
        if verbose and k % 200 == 0:
            print(k, len(jobs), flush=True)
    return n_before, n_after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mods", nargs="+", default=["EO", "IR"])
    ap.add_argument("--grow_EO", type=float, default=2.0, help="max growth into unclaimed non-black pixels (px)")
    ap.add_argument("--grow_IR", type=float, default=1.0)
    ap.add_argument("--min_keep", type=float, default=0.3)
    ap.add_argument("--outer_EO", type=int, default=1, help="erode the EO non-black mask by this many supersampled px")
    ap.add_argument("--outer_IR", type=int, default=1, help="erode the IR non-black mask by this many supersampled px")
    ap.add_argument("--shift_EO", type=int, default=1, help="move the EO mask right/down by this many supersampled px")
    ap.add_argument("--shift_IR", type=int, default=0, help="move the IR mask right/down by this many supersampled px")
    ap.add_argument("--workers", type=int, default=1, help="processes (each needs up to ~0.5 GB for EO images)")
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    params = {m: {k: getattr(args, "{}_{}".format(k, m)) for k in ("grow", "outer", "shift")} for m in ("EO", "IR")}
    n_before, n_after = snap_submission(sub, params, args.min_keep, args.mods, args.workers)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("wrote {} | objects {} -> {}".format(args.out, n_before, n_after))


if __name__ == "__main__":
    main()
