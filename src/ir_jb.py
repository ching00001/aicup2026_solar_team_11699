# -*- coding: utf-8 -*-
"""Junction-box dots on the palette IR panels (experiment, 解決方案.md 10/31).

The IR classifiers ignore the centre of a panel's short edges, where the junction box sits: the
strength of a bright dot there does not separate their top 900 palette panels from the ~13,900 they
score at the floor (AUC 0.498). Train gray images hardly ever show such dots, so the models never
learned them, and the pseudo-label negatives pushed them further down. Whether the annotators count an
unusually hot junction box (bypass diode conducting) as a hotspot was never tested on the leaderboard:
every earlier swap set had ordinary junction-box values. This module picks such panels by a fixed rule
so that one upload can test it (ir.jb_extra in a config).

Per panel: warp the quad to a canonical 24 x 42 grid (short edge on top), take a difference of
Gaussians (sigma 0.8 / 3 px, about one cell) and record its maximum inside the junction-box zones
(centre of both short edges: |u - 0.5| < 0.22 and v < 0.16 or v > 0.84) and outside them (one-pixel
border excluded). A panel is a candidate when its junction-box dot is its strongest blob and at least
`rel` above the median junction-box value of the image's panels (most junction boxes are warm), and
it is not a sliver cut by the image border (area at least `min_area` x the image's median panel area).
"""
import os

import cv2
import numpy as np

from common import TEST_DIR, imread_rgb
from ir_palette import normalize_ir

GW, GH = 24, 42
_yy, _xx = np.mgrid[0:GH, 0:GW]
_u, _v = (_xx + 0.5) / GW, (_yy + 0.5) / GH
JB_ZONE = (np.abs(_u - 0.5) < 0.22) & ((_v < 0.16) | (_v > 0.84))
BORDER = (_xx < 1) | (_xx >= GW - 1) | (_yy < 1) | (_yy >= GH - 1)


def canonical(gray, quad):
    """Panel warped to GW x GH with a short edge on top (the corner order of the quad does not matter)."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if e[0] + e[2] > e[1] + e[3]:
        q = np.roll(q, 1, 0)  # q0 -> q1 becomes a short edge
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [GW, 0], [GW, GH], [0, GH]]))
    return cv2.warpPerspective(gray, M, (GW, GH), flags=cv2.INTER_LINEAR)


def panel_blobs(gray, quad):
    """(strongest blob in the junction-box zones, strongest blob elsewhere) of one panel."""
    P = canonical(gray, quad)
    dog = cv2.GaussianBlur(P, (0, 0), 0.8) - cv2.GaussianBlur(P, (0, 0), 3.0)
    return float(dog[JB_ZONE].max()), float(dog[~(JB_ZONE | BORDER)].max())


def jb_features(det_ir):
    """{key: float32 array (n_dets, 2) = [junction-box blob, other blob]} for the palette IR images."""
    out = {}
    for key, rec in det_ir.items():
        if not rec["palette"] or not rec["dets"]:
            continue
        gray = normalize_ir(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)))[..., 0].astype(np.float32)
        out[key] = np.array([panel_blobs(gray, d["quad"]) for d in rec["dets"]], np.float32)
    return out


def select_extra(sub, det_ir, feats, conf, rel=25.0, count=60, per_image=2, min_area=0.5):
    """Panels of the made submission (before snap) to relabel as hotspot: [(key, object index)],
    largest junction-box excess first, at most per_image per image. Object indices follow
    predict.build_submission: the detections with conf >= conf, in order."""
    cands = []
    for key, f in feats.items():
        keep = [i for i, d in enumerate(det_ir[key]["dets"]) if d["conf"] >= conf]
        assert len(keep) == len(sub[key]), key
        if not keep:
            continue
        jb, other = f[keep, 0], f[keep, 1]
        excess = jb - np.median(jb)
        area = np.array([cv2.contourArea(np.asarray(det_ir[key]["dets"][i]["quad"], np.float32)) for i in keep])
        for j in range(len(keep)):
            if (sub[key][j]["label"] == "solar_panel" and excess[j] >= rel and jb[j] > other[j]
                    and area[j] >= min_area * np.median(area)):
                cands.append((-float(excess[j]), key, j))
    picks, per = [], {}
    for _, key, j in sorted(cands):
        if per.get(key, 0) < per_image:
            picks.append((key, j))
            per[key] = per.get(key, 0) + 1
            if len(picks) == count:
                break
    return picks


def relabel(sub, picks, reason):
    """Copy of sub with the picked solar_panel objects turned into hotspots (same fields as build_submission)."""
    out = {k: list(v) for k, v in sub.items()}
    for key, j in picks:
        out[key][j] = dict(out[key][j], label="hotspot", reason=reason)
    return out
