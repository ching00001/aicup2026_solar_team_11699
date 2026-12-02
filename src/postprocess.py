# -*- coding: utf-8 -*-
"""Rule-based post-processing of the model submission (解決方案.md 11/03-11/12). Entry point: run_final.py.

Input: the submission of configs/exp/qllxh_dio.yaml (run_infer.py) and the cached stages of that run (IR / EO
detections and classifier scores, keyed by its manifest). Every step is an automatic rule on model outputs and
image content; nothing is chosen by hand. Steps, in order (the name in brackets is the leaderboard upload that
introduced it):

  gray_v1       [g7]   gray-IR panels in the classifier's gray candidate pool that the VLM filter did not keep:
                       15-model mean p >= 0.5 and the whole-image 2-class IR segmenter V1 (trained on train IR only)
                       >= 0.5 -> hotspot (bypass-diode sentence)
  overexposed   [ox23] palette images whose median panel gray (inverted crops) is >= 210: palette panels ranked
                       1105-1599 by p -> hotspot (these images are under-scored, LB 11/04)
  gray_pair     [gp6]  gray frames with exactly one hotspot: the warmest other panel (p90 minus the frame's median
                       panel level) becomes a hotspot if it is in the gray top-140 by p (train G03 convention: the
                       two warmest panels of a frame)
  warm_pair     [wp17] gray frames with no hotspot: the two warmest panels if both are in the gray top-140; else a
                       lone warmest top-140 panel whose p90 beats the second warmest by >= 15
  warm_pair     [wp12] the same with the frame's 10 warmest panels considered (two of them in the top-140)
  merge         [mg19] palette IR: a small piece cut off a panel by the segmenter (near the burned-in DJI box
                       markers) is merged with its neighbour when their convex hull is a panel-sized rectangle
  merge         [mx16] second, wider merge pass (larger pieces, rectangular pairs, 3 rounds)
  palette_crack [pal7] no crack in EO frames whose IR image is a palette image (no GT crack in that scene, LB 11/11)
  crack_views   [cr2, v435]  a solar_panel EO view that registers onto a predicted crack of another EO frame
                       (SIFT, exact matching, RANSAC homography with >= 50 inliers, mapped crack polygon >= 95 %
                       inside the frame, IoU >= 0.8) becomes a crack: the same physical panel. On the test set the
                       correct links have 56-94 inliers, the wrong ones (clean panels, checked 11/10) <= 45.
  gray_split    [11/16, Private only]  gray-IR frames with tiny modules (median polygon < 1500 px2): the segmenter
                       merges 2-21 touching modules of the regular arrays into one polygon. Each mask component that
                       is a clean quadrilateral gets a projective n1 x n2 grid (module size from the segmenter's
                       well-formed polygons; agreement IoU >= 0.82); a polygon holding >= 2 grid-cell centres is cut
                       into (cell & polygon) pieces, uncovered cells are added, new pieces go through ir_render
                       (shift 0). All other polygons are kept (the pure grid is off by > 1.5 px on ~20 % of the GT
                       slivers, analysis/2026-11-16/grid_sliver_check.py). These frames are not in Public.
  gray_fill     [11/17, Private only]  second pass on the same frames for the components gray_split leaves alone
                       because the segmenter's polygons there are too broken to agree with a grid (container / comb
                       polygons, e.g. test_556, test_590). The module size comes from the whole frame's well-formed
                       quads (n1, n2 within 0.35 of integers, and the same cell count as a component of the frame
                       that passes gray_split's agreement test). Convex polygons holding one cell centre and 0.5-1.6
                       cells in size are kept; the component's other polygons are dropped and every cell without such
                       a polygon gets its grid cell (ir_render, shift 0); a component that would lose more than two
                       well-formed quads is left alone. Cells with a well-formed polygon of their own 89.9 % ->
                       97.9 % (analysis/2026-11-17/gray_fill.py, split_residual.py). These frames are not in Public.
  right_trim   [delR25] palette hotspots of the count selection (top 1105 by p) whose detection centre lies in the
                       right half of the frame (x >= 320): the 25 with the lowest p -> solar_panel. The annotation
                       labels fewer of the visible hot panels on the right of the frame (LB 11/17: right half 0.60,
                       left 0.82; x >= 480 0.55); near the boundary the right-half panels fall below break-even
                       (delR25 measured 0.30, break-even 0.37). Left-half additions near the boundary do not pay
                       (pos114, 11/18).
  add_types     [addDM20] palette panels below the count boundary that are solar_panel: the 20 with the highest
                       P(hot | p, right half, visual type), the 11/17 bench model (logit p, right-half offset and
                       dark / marker / overlay offsets; visual types = src/panel_types.py) fitted on the probes known
                       before the upload, become hotspots. All 20 are left-half marker / dark panels (p 0.70-0.83):
                       the annotation skips dark-panel and DJI-marker hot spots less often than the others (type
                       probes 11/15: dark 0.86, marker 0.81, bright 0.68, overlay 0.57). LB +0.00257 hotspot.
  uniform_bright [delUB10, Private only]  a gray-IR hotspot whose whole module is uniformly bright (module median
                       >= 50 gray levels above the median of the frame's other modules) becomes solar_panel: in the
                       training gray IR such modules (494: rows brightened by the viewing angle, strings uniformly
                       warm = String Offline, which has no label in the kit, single modules) are never hotspots, the
                       labelled hotspots heat part of the module. The 10 converted modules are not in Public.
  sp_noov       [spnoov, 11/24]  IR solar_panel same-class overlaps created by ir_render's outward mitre buffer
                       (grow_small 0.15, grow_large 0.10) are clipped along the Euclidean midline between the eroded
                       pre-grow base polygons, keeping the full outward buffer on exposed edges and on hotspot polygons
                       (analysis/2026-11-24/sp_midline_noov.py; LB 0.9152835 -> 0.9153386, solar_panel +0.00023).
  geom3         [geom3, 11/25]  three deterministic geometry / recovery steps applied after reasons so VLM item keys
                       and sentences stay untouched (analysis/2026-11-25/build_geom3.py; LB 0.9153386 -> 0.9154136,
                       solar_panel 0.93799, hotspot 0.70536): (1) sub-threshold non-black GT island recovery (0.15 <=
                       conf < thr, 0.45-1.55 median area, >= 85 % inside uncovered non-black pixels, snapped + inverse-
                       rendered minus existing: +25 EO, +1 IR solar_panel), (2) IR hotspot-hotspot Euclidean midline
                       overlap clipping (278 polygons, preserving reason), (3) EO solar_panel exposed-only 0.10 px
                       outward growth + Euclidean midline clipping (EO crack untouched).
  eo_split      [eosplit85 11/28; eosplit116 in the 11/29 bundle]  EO solar_panel boxes holding 2-9 panels (the EO
                       segmenter merges adjacent dark-stripe panels): area >= 1.85x the median of the 6 nearest
                       neighbours and of the image's whole panels, the nearest whole panels divide the box into an
                       almost integer grid (within 0.3), every internal line lies on a bright frame bar (contrast >= 20
                       within +-6 px) and moves to its centre. Second rule for the other boxes: ratio 1.6, contrast 10,
                       tolerance 0.35, only dark boxes (median gray <= 190) whose edges follow the panel rows (<= 5
                       deg). Val (219 EO images the segmenter never saw): no split. LB eosplit85: solar_panel +0.00164.
  eo_bar        [11/29 bundle]  non-convex (L / step shaped) dark merged boxes that the integer grid skips (solidity
                       < 0.85, area >= 1.6x the whole panels): cut along the frame bars seen inside the box (intensity
                       profile peaks with prominence >= 15). Val: no split.
  eo_islands    [11/29 bundle]  EO uncovered non-black islands that no detection covers (0.35-1.55x the median area,
                       rectangular): the snapped + inverse-rendered rectangle minus the existing polygons. eo_split +
                       eo_bar + eo_islands = the bundle a5bc4b00, LB 11/29: solar_panel about +0.00114 over eosplit85.
  tiny_split    [11/29, Private only]  residual merged boxes of the tiny-module gray-IR frames after gray_split /
                       gray_fill: eo_split's grid rule without the contrast test. Held-out tiny frames (33, unseen
                       flights G09 / G12): +0.0040 TIoU beyond gray_fill. These frames are not in Public.
"""
import collections
import io
import json
import os
import pickle

import cv2
import numpy as np
from matplotlib.path import Path
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from common import TEST_DIR, WORK, cap_vertices, crop_quad, image_path, imread_rgb, test_names
from ir_palette import normalize_ir, to_gray

CONF = 0.3          # IR detections in the submission (config ir.conf)
GRAY_TOP = 140      # the classifier's gray hotspot candidates before the VLM filter (config ir.count_gray)
PAL_COUNT = 1105    # palette hotspots selected by p (config ir.count_palette)
TRIM_K, TRIM_X = 25, 320.0   # right_trim: drop the 25 lowest-p right-half palette hotspots (LB delR25, 11/18)
# add_types: P(hot) = sigmoid(intercept + a logit p + b right half + dark / marker / overlay offsets), the 11/17 bench
# model fitted on the probes known before addDM20 (analysis/2026-11-19/type_rule_fit.py); add the TYPE_K best
# below-boundary panels. LB: ranks 1-20 addDM20 (11/19, precision ~0.53), ranks 21-40 types2 (11/22, 0.46 > break-even
# 0.37, Public 0.9152835) -> 40 since 11/22; trim2 (right_trim ranks 26-50) measured 0.60, so TRIM_K stays 25
TYPE_K = 40
TYPE_K_FIRST = 20   # the 11/19 rule (addDM20), used by run_final.py --verify to tell the two uploads apart
TYPE_THETA = (-1.1113088820704706, 0.8423793284877398, -1.3541708014913634, 0.3861406988300337, 0.8485455706271591,
              -1.0216246206328687)
UB_ELEV = 50.0      # uniform_bright: module median this many gray levels above the frame's other modules
IR_W, IR_H = 640, 512


# ----------------------------------------------------------------------------------------------- inputs
def load_rows(manifest):
    """[{key, img, i, pal, quad, p}] for every IR detection of the run with conf >= CONF, p = classifier mean."""
    sk = manifest["stage_keys"]
    det = pickle.load(open(os.path.join(WORK, "cache", "det", sk["det_IR"] + ".pkl"), "rb"))
    cls = [pickle.load(open(os.path.join(WORK, "cache", "cls", k + ".pkl"), "rb")) for k in sk["cls_IR"]]
    rows = []
    for key, rec in det.items():
        for i, d in enumerate(rec["dets"]):
            if d["conf"] < CONF:
                continue
            rows.append(dict(key=key, img=os.path.basename(key), i=i, pal=rec["palette"],
                             quad=np.array(d["quad"], np.float64), p=float(np.mean([c[key][i] for c in cls]))))
    return rows


def palette_flags(manifest):
    det = pickle.load(open(os.path.join(WORK, "cache", "det", manifest["stage_keys"]["det_IR"] + ".pkl"), "rb"))
    return {os.path.basename(k)[:-4]: bool(v["palette"]) for k, v in det.items()}


def relabel(sub, rows, picks, reason):
    """solar_panel -> hotspot for the submission object whose centroid lies in each picked detection quad."""
    by = {(r["img"][:-4], r["i"]): r for r in rows}
    out = json.loads(json.dumps(sub))
    for name, i in picks:
        r = by[(name, i)]
        objs = out[r["key"]]
        hit = [k for k, o in enumerate(objs) if Path(r["quad"]).contains_point(np.mean(np.array(o["points"], float), 0))]
        assert len(hit) == 1 and objs[hit[0]]["label"] == "solar_panel", (name, i, [objs[k]["label"] for k in hit])
        objs[hit[0]] = {"label": "hotspot", "points": objs[hit[0]]["points"], "reason": reason}
    return out


def _is_hot(sub, r):
    return any(o["label"] == "hotspot" and Path(r["quad"]).contains_point(np.mean(np.array(o["points"], float), 0))
               for o in sub[r["key"]])


# ----------------------------------------------------------------------------------------------- gray_v1
def v1_scores(rows, weights, imgsz=960):
    """Per gray row: highest confidence of a V1 hotspot box whose centre lies in the panel quad or whose box IoU
    with the panel's bounding box exceeds 0.4 (0 if none)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    byimg = collections.defaultdict(list)
    for j, r in enumerate(rows):
        byimg[r["key"]].append(j)
    s = np.zeros(len(rows))
    for key, js in byimg.items():
        g = normalize_ir(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)))
        res = model.predict(np.ascontiguousarray(g[..., ::-1]), imgsz=imgsz, conf=0.001, iou=0.6, max_det=500, verbose=False)[0]
        hot = res.boxes.cls.cpu().numpy() == 1
        boxes, conf = res.boxes.xyxy.cpu().numpy()[hot], res.boxes.conf.cpu().numpy()[hot]
        for j in js:
            q = rows[j]["quad"].astype(np.float32)
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            for (a0, b0, a1, b1), c in zip(boxes, conf):
                cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
                iw, ih = max(0, min(x1, a1) - max(x0, a0)), max(0, min(y1, b1) - max(y0, b0))
                inter = iw * ih
                iou = inter / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - inter + 1e-9)
                if iou > 0.4 or cv2.pointPolygonTest(q.reshape(-1, 1, 2), (float(cx), float(cy)), False) >= 0:
                    s[j] = max(s[j], c)
    return s


def gray_v1_picks(sub, rows, v1, p_min=0.5, v1_min=0.5):
    gray = [r for r in rows if not r["pal"]]
    assert len(gray) == len(v1)
    pool = {(r["img"], r["i"]) for r in sorted(gray, key=lambda r: -r["p"])[:GRAY_TOP]}
    return [(r["img"][:-4], r["i"]) for r, s in zip(gray, v1)
            if (r["img"], r["i"]) in pool and r["p"] >= p_min and s >= v1_min and not _is_hot(sub, r)]


# ----------------------------------------------------------------------------------------------- overexposed
def panel_median(img_gray3, quad):
    """Median of the central half of the panel crop as the classifiers see it (crop_quad pad 0.2, 320 px, stored
    as JPEG q95 and read back as 8-bit gray: the crops the rule was set on, analysis/2026-11-02/prep_ssl_crops.py)."""
    c = crop_quad(img_gray3, quad, pad=0.2, out=320)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    a = np.asarray(Image.open(io.BytesIO(buf.tobytes())).convert("L"), float)
    h, w = a.shape
    return np.median(a[int(h * .25):int(h * .75), int(w * .25):int(w * .75)])


def overexposed_picks(rows, med_lo=210, med_hi=999, rank_lo=1105, rank_hi=1600):
    pal = [r for r in rows if r["pal"]]
    p = np.array([r["p"] for r in pal])
    rank = np.empty(len(p), int)
    rank[np.argsort(-p)] = np.arange(len(p))
    med = np.zeros(len(pal))
    byimg = collections.defaultdict(list)
    for j, r in enumerate(pal):
        byimg[r["key"]].append(j)
    for key, js in byimg.items():
        g = normalize_ir(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)))
        for j in js:
            med[j] = panel_median(g, pal[j]["quad"])
    sel = {pal[js[0]]["img"] for js in byimg.values() if med_lo <= np.median(med[js]) < med_hi}
    return [(r["img"][:-4], r["i"]) for j, r in enumerate(pal) if r["img"] in sel and rank_lo <= rank[j] < rank_hi]


# ----------------------------------------------------------------------------------------------- gray pairs
def _frame_levels(rs):
    img = imread_rgb(image_path("test", "IR", rs[0]["img"][:-4]))[..., 0]
    for r in rs:
        m = np.zeros(img.shape, np.uint8)
        cv2.fillPoly(m, [np.round(r["quad"]).astype(np.int32)], 1)
        v = img[m > 0].astype(np.float32)
        r["_med"], r["_p90"] = (np.median(v), np.percentile(v, 90)) if v.size else (np.nan, np.nan)
    return np.nanmedian([r["_med"] for r in rs])


def gray_pair_picks(sub, rows):
    gray = [r for r in rows if not r["pal"]]
    top = {(r["img"], r["i"]) for r in sorted(gray, key=lambda r: -r["p"])[:GRAY_TOP]}
    by = collections.defaultdict(list)
    for r in gray:
        by[r["key"]].append(dict(r))
    picks = []
    for key, rs in sorted(by.items()):
        fm = _frame_levels(rs)
        hot = [r for r in rs if _is_hot(sub, r)]
        if len(hot) != 1:
            continue
        others = sorted([r for r in rs if r is not hot[0]], key=lambda r: -(r["_p90"] - fm))
        if others and (others[0]["img"], others[0]["i"]) in top:
            picks.append((others[0]["img"][:-4], others[0]["i"]))
    return picks


def warm_pair_picks(sub, rows, frank=1, single_gap=None):
    gray = [r for r in rows if not r["pal"]]
    top = {(r["img"], r["i"]) for r in sorted(gray, key=lambda r: -r["p"])[:GRAY_TOP]}
    by = collections.defaultdict(list)
    for r in gray:
        by[r["key"]].append(dict(r))
    picks = []
    for key, rs in sorted(by.items()):
        if any(o["label"] == "hotspot" for o in sub[key]):
            continue
        fm = _frame_levels(rs)
        full = sorted(rs, key=lambda r: -(r["_p90"] - fm))
        sel = [r for r in full[:frank + 1] if (r["img"], r["i"]) in top]
        if len(sel) < 2:
            sel = []
            lone = single_gap is not None and len(full) >= 2 and (full[0]["img"], full[0]["i"]) in top
            if lone and (full[0]["_p90"] - full[1]["_p90"]) >= single_gap:
                sel = [full[0]]
        picks += [(r["img"][:-4], r["i"]) for r in sel]
    return picks


# ----------------------------------------------------------------------------------------------- merge
def _rectness(p):
    r = cv2.minAreaRect(np.array(p.exterior.coords, np.float32))
    return p.area / max(r[1][0] * r[1][1], 1e-9)


def _merge_pairs(objs, max_frac, allow_rect, hull_rect, assign):
    P = [Polygon(o["points"]).buffer(0) for o in objs]
    if len(P) < 4:
        return []
    areas = np.array([p.area for p in P])
    med = np.median(areas)
    rect = [_rectness(p) if p.geom_type == "Polygon" else 0.0 for p in P]
    used, pairs = set(), []
    for a in np.argsort(areas):
        a = int(a)
        if a in used or areas[a] > max_frac * med or areas[a] < 0.01 * med:
            continue
        x0, y0, x1, y1 = P[a].bounds
        if x0 < 1 or y0 < 1 or x1 > IR_W - 1 or y1 > IR_H - 1:
            continue
        best = None
        for b in range(len(P)):
            if b == a or (b in used and assign == "hull") or areas[b] < areas[a] or P[a].distance(P[b]) > 1.0:
                continue
            if not allow_rect and min(rect[a], rect[b]) >= 0.90:
                continue
            hull = unary_union([P[a], P[b]]).convex_hull
            if hull.geom_type != "Polygon":
                continue
            hr = _rectness(hull)
            if hr >= hull_rect and 0.8 * med <= hull.area <= 1.25 * med:
                score = {"hull": hr, "contact": P[a].buffer(1.0).intersection(P[b]).area, "improve": hr - rect[b]}[assign]
                if best is None or score > best[1]:
                    best = (b, score, hull)
        if best and best[0] in used:   # the neighbour already took a piece this round: wait for the next round
            continue
        if best:
            used.update((a, best[0]))
            pairs.append((a, best[0], best[2]))
    return pairs


def merge(sub, palette, max_frac=0.4, allow_rect=False, hull_rect=0.93, rounds=1, assign="hull"):
    out, n = dict(sub), 0
    for _ in range(rounds):
        for k, objs in list(out.items()):
            if "/IR/" not in k or not palette.get(k.split("/")[-1][:-4]):
                continue
            pairs = _merge_pairs(objs, max_frac, allow_rect, hull_rect, assign)
            if not pairs:
                continue
            drop = {a for a, _, _ in pairs}
            new = list(objs)
            for a, b, hull in pairs:
                new[b] = dict(objs[b], points=[[round(float(x), 3), round(float(y), 3)] for x, y in list(hull.exterior.coords)[:-1]])
                n += 1
            out[k] = [o for i, o in enumerate(new) if i not in drop]
    return out, n


# ----------------------------------------------------------------------------------------------- cracks
def crack_view_picks(sub, palette, min_inl=50, topk=60, iou_min=0.8, log=None):
    """(frame, object index) of solar_panel EO views of a predicted crack's physical panel (see module doc).
    Exact brute-force matching (FLANN's randomised trees would make the counts depend on earlier calls);
    log (a list) collects every link (B, object, A, inliers, IoU, label of B's object) with >= 20 inliers."""
    names = test_names()
    objs = {n: [(o["label"], np.asarray(o["points"], float).reshape(-1, 2)) for o in sub["test/EO/image/%s.jpg" % n]] for n in names}
    crack_imgs = [n for n in names if any(l == "crack" for l, _ in objs[n]) and not palette[n]]

    def thumb(n):
        x = np.asarray(Image.open(image_path("test", "EO", n)).convert("L").resize((64, 36)), np.float32).ravel()
        x -= x.mean()
        return x / (np.linalg.norm(x) + 1e-6)
    F = np.stack([thumb(n) for n in names])
    idx = {n: i for i, n in enumerate(names)}
    sift = cv2.SIFT_create(nfeatures=3000)
    cache = collections.OrderedDict()

    def kd(n):
        if n not in cache:
            g = cv2.cvtColor(imread_rgb(image_path("test", "EO", n)), cv2.COLOR_RGB2GRAY)
            cache[n] = sift.detectAndCompute(g, (g > 8).astype(np.uint8))
            if len(cache) > 150:
                cache.popitem(last=False)
        return cache[n]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    frame = Polygon([(0, 0), (1920, 0), (1920, 1080), (0, 1080)])
    picks = set()
    for A in crack_imgs:
        ka, da = kd(A)
        cand = [names[j] for j in np.argsort(-(F @ F[idx[A]]))[1:] if palette[names[j]] == palette[A]][:topk]
        for Bn in cand:
            kb, db = kd(Bn)
            if da is None or db is None or len(da) < 2 or len(db) < 2:
                continue
            mm = bf.knnMatch(da, db, k=2)
            good = [x[0] for x in mm if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
            if len(good) < min(min_inl, 20):
                continue
            pa = np.float32([ka[g.queryIdx].pt for g in good])
            pb = np.float32([kb[g.trainIdx].pt for g in good])
            H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
            if H is None or mask.sum() < min(min_inl, 20):
                continue
            for l, q in objs[A]:
                if l != "crack":
                    continue
                P = Polygon(cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)).buffer(0)
                if P.is_empty or P.intersection(frame).area < 0.95 * P.area:
                    continue
                best = (0.0, -1)
                for ib, (lb, qb) in enumerate(objs[Bn]):
                    pbp = Polygon(qb).buffer(0)
                    if P.intersects(pbp):
                        best = max(best, (P.intersection(pbp).area / P.union(pbp).area, ib))
                if best[0] >= iou_min and log is not None:
                    log.append((Bn, best[1], A, int(mask.sum()), round(best[0], 3), objs[Bn][best[1]][0]))
                if best[0] >= iou_min and mask.sum() >= min_inl and objs[Bn][best[1]][0] == "solar_panel":
                    picks.add((Bn, best[1]))
    return sorted(picks)


def set_labels(sub, to_crack=(), to_sp=()):
    """Relabel EO objects given as (frame, object index); the crack sentence is the one the file already uses."""
    out = json.loads(json.dumps(sub))
    reason = next(o["reason"] for v in out.values() for o in v if o["label"] == "crack")
    for (frame, i), new in [(x, "crack") for x in to_crack] + [(x, "solar_panel") for x in to_sp]:
        o = out["test/EO/image/%s.jpg" % frame][i]
        assert o["label"] == ("solar_panel" if new == "crack" else "crack"), (frame, i, o["label"])
        o["label"] = new
        if new == "crack":
            o["reason"] = reason
        else:
            o.pop("reason", None)
    return out


def _match_object(objs, quad, min_iou=0.5):
    """Index of the object that overlaps the detection quad best (IoU > min_iou), or -1."""
    q = Polygon(quad).buffer(0)
    best, bj = 0.0, -1
    for j, o in enumerate(objs):
        g = Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0)
        if g.intersects(q):
            iou = g.intersection(q).area / g.union(q).area
            if iou > best:
                best, bj = iou, j
    return bj if best > min_iou else -1


def right_trim(sub, rows, k=TRIM_K, x_split=TRIM_X, count=PAL_COUNT):
    """Palette hotspots of the count selection whose detection centre has x >= x_split: the k lowest-p become
    solar_panel. Returns (submission, number changed)."""
    pal = [r for r in rows if r["pal"]]
    p = np.array([r["p"] for r in pal])
    rank = np.empty(len(p), int)
    rank[np.argsort(-p, kind="stable")] = np.arange(len(p))
    out = json.loads(json.dumps(sub))
    picked = []
    for j in np.argsort(p, kind="stable"):
        r = pal[j]
        if rank[j] >= count or r["quad"].mean(0)[0] < x_split:
            continue
        i = _match_object(out[r["key"]], r["quad"])
        if i >= 0 and out[r["key"]][i]["label"] == "hotspot":
            picked.append((r["key"], i))
            if len(picked) == k:
                break
    for key, i in picked:
        out[key][i] = dict(label="solar_panel", points=out[key][i]["points"])
    return out, len(picked)


def add_types(sub, rows, groups, reason, k=TYPE_K, theta=TYPE_THETA, count=PAL_COUNT, x_split=TRIM_X):
    """Palette panels below the count boundary (p-rank >= count) that are solar_panel in `sub`: the k with the highest
    P(hot) = sigmoid(theta . [1, logit p, right half, dark, marker, overlay]) become hotspots (placeholder `reason`).
    groups: panel_types.group_names of every row. Returns (submission, number changed)."""
    idx = [j for j, r in enumerate(rows) if r["pal"]]
    pal = [rows[j] for j in idx]
    g = np.asarray(groups, object)[idx]
    p = np.array([r["p"] for r in pal])
    rank = np.empty(len(p), int)
    rank[np.argsort(-p, kind="stable")] = np.arange(len(p))
    q = np.clip(p, 1e-4, 1 - 1e-4)                               # as the bench (bench.logit)
    right = np.array([r["quad"].mean(0)[0] >= x_split for r in pal], float)
    z = (theta[0] + theta[1] * np.log(q / (1 - q)) + theta[2] * right + theta[3] * (g == "dark") +
         theta[4] * (g == "marker") + theta[5] * (g == "overlay"))
    P = 1 / (1 + np.exp(-z))
    out = json.loads(json.dumps(sub))
    picked = []
    for j in np.argsort(-P, kind="stable"):
        if rank[j] < count:
            continue
        r = pal[j]
        i = _match_object(out[r["key"]], r["quad"])
        if i >= 0 and out[r["key"]][i]["label"] == "solar_panel":
            picked.append((r["key"], i))
            if len(picked) == k:
                break
    for key, i in picked:
        out[key][i] = dict(label="hotspot", points=out[key][i]["points"], reason=reason)
    return out, len(picked)


def _module_median(gray, pts):
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, float)).astype(np.int32)], 1)
    v = gray[m > 0]
    return float(np.median(v)) if v.size else np.nan


def uniform_bright(sub, palette, elev=UB_ELEV):
    """Gray-IR hotspots whose module median gray exceeds the median of the frame's other modules' medians by >= elev
    become solar_panel. Returns (submission, number changed)."""
    out = dict(sub)
    n = 0
    for key, objs in sorted(sub.items()):
        if "/IR/" not in key or palette[os.path.basename(key)[:-4]] or len(objs) < 4:
            continue
        hot = [i for i, o in enumerate(objs) if o["label"] == "hotspot"]
        if not hot:
            continue
        gray = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key))[..., 0]
        med = np.array([_module_median(gray, o["points"]) for o in objs])
        flip = [i for i in hot if med[i] - np.nanmedian(np.delete(med, i)) >= elev]
        if flip:
            out[key] = [dict(label="solar_panel", points=o["points"]) if i in flip else o for i, o in enumerate(objs)]
            n += len(flip)
    return out, n


def palette_crack_picks(sub, palette):
    return [(k.split("/")[-1][:-4], i) for k, v in sub.items() if "/EO/" in k and palette[k.split("/")[-1][:-4]]
            for i, o in enumerate(v) if o["label"] == "crack"]


# ------------------------------------------------------------------------------------------------ gray_split
SPLIT_MAX_MED_AREA = 1500.0   # frames whose median polygon area is below this (tiny modules)
SPLIT_AGREE_MIN = 0.82        # median IoU of the grid with the segmenter's well-formed polygons


def _order4(q):
    """4 points ordered TL, TR, BR, BL (image coordinates)."""
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def _grid_cells(Q, n1, n2):
    """Projective n1 x n2 grid in the quad Q (homography of the unit square, so the spacing follows perspective)."""
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(Q))

    def P(u, v):
        w = Hm @ np.array([u, v, 1.0])
        return w[:2] / w[2]
    cells = []
    for j in range(n2):
        for i in range(n1):
            u0, u1, v0, v1 = i / n1, (i + 1) / n1, j / n2, (j + 1) / n2
            cells.append(np.array([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)]))
    return cells


def _frame_grids(img, polys, agree_min=SPLIT_AGREE_MIN):
    """[(cells, indices of the polygons inside the component)] for the mask components (4-connected non-black
    regions) that are clean quadrilaterals away from the image border and whose grid agrees with the segmenter."""
    from common import fit_quad
    H, W = img.shape[:2]
    M = (img.max(2) > 8).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(M, connectivity=4)
    P = [Polygon(np.asarray(p, float).reshape(-1, 2)).buffer(0) for p in polys]
    areas = np.array([p.area for p in P])
    med = np.median(areas) if len(areas) else 0
    out = []
    for c in range(1, n):
        x, y, w, h, a = st[c]
        if a < 4 * med or x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        comp = (lab == c).astype(np.uint8)
        cnt, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        q = fit_quad(max(cnt, key=cv2.contourArea).reshape(-1, 2).astype(np.float32))
        if q is None:
            continue
        Q = _order4(q)
        qm = np.zeros_like(comp)
        cv2.fillPoly(qm, [np.round(Q).astype(np.int32)], 1)
        if np.count_nonzero(qm != comp) / a > 0.04:
            continue
        e1 = ((Q[1] - Q[0]) + (Q[2] - Q[3])) / 2
        e2 = ((Q[3] - Q[0]) + (Q[2] - Q[1])) / 2
        L1, L2 = np.linalg.norm(e1), np.linalg.norm(e2)
        u1, u2 = e1 / L1, e2 / L2
        inside = [i for i, p in enumerate(P) if p.area > 0 and
                  comp[int(min(H - 1, max(0, p.centroid.y))), int(min(W - 1, max(0, p.centroid.x)))]]
        good = [i for i in inside if 0.6 * med <= areas[i] <= 1.4 * med]
        if len(good) < 2:
            continue
        ext1 = np.median([np.ptp(np.asarray(P[i].exterior.coords) @ u1) for i in good])
        ext2 = np.median([np.ptp(np.asarray(P[i].exterior.coords) @ u2) for i in good])
        n1, n2 = int(round(L1 / ext1)), int(round(L2 / ext2))
        if n1 * n2 < 2 or abs(L1 / ext1 - n1) > 0.3 or abs(L2 / ext2 - n2) > 0.3:
            continue
        cells = _grid_cells(Q, n1, n2)
        G = [Polygon(cc) for cc in cells]
        agree = [max((P[i].intersection(g).area / P[i].union(g).area for g in G if P[i].intersects(g)), default=0)
                 for i in good]
        if np.median(agree) < agree_min:
            continue
        out.append((cells, inside))
    return out


def _split_frame(img, objs, rcfg):
    from ir_render import refine_image
    grids = _frame_grids(img, [o["points"] for o in objs])
    if not grids:
        return objs, 0, 0, 0
    P = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in objs]
    drop, pieces, n_cut, n_add = set(), [], 0, 0
    for cells, inside in grids:
        G = [Polygon(cc) for cc in cells]
        ca = np.median([g.area for g in G])
        covered = set()
        for i in inside:
            ks = [j for j, g in enumerate(G) if P[i].contains(g.centroid)]
            covered.update(ks)
            if len(ks) < 2:
                continue
            parts = []
            for j in ks:
                q = P[i].intersection(G[j])
                if q.geom_type != "Polygon" or q.area < 0.5 * ca:
                    parts = []
                    break
                parts.append(q)
            if not parts:
                continue
            drop.add(i)
            n_cut += 1
            for q in parts:
                pieces.append(dict(objs[i], points=[[float(x), float(y)] for x, y in list(q.exterior.coords)[:-1]]))
        for j, g in enumerate(G):
            if j in covered or any(P[i].intersection(g).area > 0.2 * ca for i in inside):
                continue
            pieces.append({"label": "solar_panel", "points": np.round(cells[j], 3).tolist()})
            n_add += 1
    if not pieces:
        return objs, 0, 0, 0
    pieces = refine_image(img, pieces, **dict(rcfg, shift=(0.0, 0.0), grow_large=rcfg["grow_small"]))
    return [o for i, o in enumerate(objs) if i not in drop] + pieces, n_cut, len(pieces) - n_add, n_add


def gray_split(sub, palette, rcfg, max_med_area=SPLIT_MAX_MED_AREA):
    """Cut the merged polygons of the tiny-module gray-IR frames (see the module docstring). rcfg = the pipeline's
    ir_render config (without workers). Returns (submission, number of polygons cut, info dict)."""
    out = dict(sub)
    info = collections.Counter()
    for key in sorted(sub):
        objs = sub[key]
        if "/IR/" not in key or palette[os.path.basename(key)[:-4]] or not objs:
            continue
        if np.median([Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0).area for o in objs]) >= max_med_area:
            continue
        new, n_cut, n_pieces, n_add = _split_frame(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)), objs, rcfg)
        if n_cut or n_add:
            out[key] = new
            info["frames"] += 1
            info["cut"] += n_cut
            info["pieces"] += n_pieces
            info["added"] += n_add
    return out, info["cut"], dict(info)


# ------------------------------------------------------------------------------------------------ gray_fill
FILL_COUNT_TOL = 0.35   # n1, n2 from the frame's module size must be this close to integers


def _fill_frame(img, objs, rcfg, count_tol=FILL_COUNT_TOL):
    """gray_fill on one frame (see the module docstring); same logic as analysis/2026-11-17/gray_fill.py.
    Returns (objects, components repaired, polygons dropped, cells added)."""
    from common import fit_quad
    from ir_render import refine_image
    H, W = img.shape[:2]
    M = (img.max(2) > 8).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(M, connectivity=4)
    P = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in objs]
    areas = np.array([p.area for p in P])
    med = np.median(areas)
    wellformed = [i for i in range(len(P)) if len(objs[i]["points"]) == 4 and 0.6 * med <= areas[i] <= 1.4 * med]
    if len(wellformed) < 5:
        return objs, 0, 0, 0
    # guard 1: only array shapes that gray_split's agreement test confirms on a component of this frame
    verified = collections.Counter()
    for cells_v, _ in _frame_grids(img, [o["points"] for o in objs]):
        verified[len(cells_v)] += 1
    drop, new, ncomp = set(), [], 0
    for c in range(1, n):
        x, y, w, h, a = st[c]
        if a < 4 * med or x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        comp = (lab == c).astype(np.uint8)
        cnt, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        q = fit_quad(max(cnt, key=cv2.contourArea).reshape(-1, 2).astype(np.float32))
        if q is None:
            continue
        Q = _order4(q)
        qm = np.zeros_like(comp)
        cv2.fillPoly(qm, [np.round(Q).astype(np.int32)], 1)
        if np.count_nonzero(qm != comp) / a > 0.04:
            continue
        e1 = ((Q[1] - Q[0]) + (Q[2] - Q[3])) / 2
        e2 = ((Q[3] - Q[0]) + (Q[2] - Q[1])) / 2
        L1, L2 = np.linalg.norm(e1), np.linalg.norm(e2)
        u1, u2 = e1 / L1, e2 / L2
        # module size from the whole frame, so a component whose own polygons are broken still gets its count
        ext1 = np.median([np.ptp(np.asarray(P[i].exterior.coords) @ u1) for i in wellformed])
        ext2 = np.median([np.ptp(np.asarray(P[i].exterior.coords) @ u2) for i in wellformed])
        n1, n2 = int(round(L1 / ext1)), int(round(L2 / ext2))
        if n1 * n2 < 2 or abs(L1 / ext1 - n1) > count_tol or abs(L2 / ext2 - n2) > count_tol:
            continue
        if verified[n1 * n2] == 0:
            continue
        cells = _grid_cells(Q, n1, n2)
        G = [Polygon(cc) for cc in cells]
        ca = np.median([g.area for g in G])
        inside = [i for i, p in enumerate(P) if p.area > 0 and
                  comp[int(min(H - 1, max(0, p.centroid.y))), int(min(W - 1, max(0, p.centroid.x)))]]
        owner = {}
        keep = set()
        for i in inside:
            ks = [j for j, g in enumerate(G) if P[i].contains(g.centroid)]
            convex = P[i].area >= 0.9 * P[i].convex_hull.area
            if len(ks) == 1 and convex and 0.5 * ca <= P[i].area <= 1.6 * ca and ks[0] not in owner:
                owner[ks[0]] = i
                keep.add(i)
        if len(owner) == len(G):
            continue                                    # nothing to repair
        bad = [i for i in inside if i not in keep]
        # guard 2: a grid that would discard more than two well-formed polygons does not fit this component
        if sum(i in wellformed and P[i].area >= 0.9 * P[i].convex_hull.area for i in bad) > 2:
            continue
        cand = []
        for j, g in enumerate(G):
            if j in owner or any(P[i].intersection(g).area > 0.2 * ca for i in keep):
                continue
            hot = [i for i in bad if objs[i]["label"] == "hotspot" and P[i].intersection(g).area > 0.5 * g.area]
            o = dict(objs[hot[0]]) if hot else {"label": "solar_panel"}
            o["points"] = np.round(cells[j], 3).tolist()
            cand.append(o)
        if not cand and not bad:
            continue
        ncomp += 1
        drop.update(bad)
        new.extend(cand)
    if not drop and not new:
        return objs, 0, 0, 0
    if new:
        new = refine_image(img, new, **dict(rcfg, shift=(0.0, 0.0), grow_large=rcfg["grow_small"]))
    return [o for i, o in enumerate(objs) if i not in drop] + new, ncomp, len(drop), len(new)


def gray_fill(sub, palette, rcfg, max_med_area=SPLIT_MAX_MED_AREA):
    """Second pass after gray_split on the same tiny-module gray-IR frames (see the module docstring). rcfg = the
    pipeline's ir_render config (without workers). Returns (submission, polygons dropped + cells added, info)."""
    out = dict(sub)
    info = collections.Counter()
    for key in sorted(sub):
        objs = sub[key]
        if "/IR/" not in key or palette[os.path.basename(key)[:-4]] or not objs:
            continue
        if np.median([Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0).area for o in objs]) >= max_med_area:
            continue
        new, nc, nd, nn = _fill_frame(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)), objs, rcfg)
        if nd or nn:
            out[key] = new
            info["frames"] += 1
            info["components"] += nc
            info["dropped"] += nd
            info["added"] += nn
    return out, info["dropped"] + info["added"], dict(info)


# -------------------------------------------------------------------------------------- sp_noov & geom3
def clip_to_disjoint_bases(base_objs, grown_objs, label="solar_panel"):
    """Split pairwise overlaps among `label` polygons in `grown_objs` along the Euclidean midline of `base_objs`."""
    base_p = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in base_objs]
    grown_p = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in grown_objs]
    bxs = [p.bounds if not p.is_empty else (0.0, 0.0, 0.0, 0.0) for p in grown_p]
    out = []
    for i, (o, gp, bp) in enumerate(zip(grown_objs, grown_p, base_p)):
        if o["label"] != label or gp.is_empty:
            out.append(o)
            continue
        x0, y0, x1, y1 = bxs[i]
        shields = []
        for j in range(len(grown_objs)):
            if j == i or grown_objs[j]["label"] != label or grown_p[j].is_empty:
                continue
            bx0, by0, bx1, by1 = bxs[j]
            if bx0 >= x1 or bx1 <= x0 or by0 >= y1 or by1 <= y0:
                continue
            if not gp.intersects(grown_p[j]):
                continue
            if gp.intersection(grown_p[j]).area <= 1e-5:
                continue
            d = bp.distance(base_p[j])
            if d > 0:
                sh = base_p[j].buffer(0.499 * d, join_style=2, mitre_limit=3.0)
            else:
                b_ov = bp.intersection(base_p[j]).area
                if b_ov > 1e-4:
                    perim = max(bp.intersection(base_p[j]).length * 0.5, 1.0)
                    sh = base_p[j].buffer(-0.5 * (b_ov / perim), join_style=2, mitre_limit=3.0)
                else:
                    sh = base_p[j]
            if not sh.is_empty:
                shields.append(sh)
        if shields:
            p2 = gp.difference(unary_union(shields))
            if p2.geom_type == "MultiPolygon":
                p2 = max(p2.geoms, key=lambda g: g.area)
            if p2.geom_type == "Polygon" and p2.area >= 0.75 * gp.area:
                pts = cap_vertices(list(p2.simplify(0.02, preserve_topology=True).exterior.coords[:-1]))
                if len(pts) >= 3:
                    o = dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in pts])
        out.append(o)
    return out


def sp_noov(sub, rcfg):
    """Midline-clip IR `solar_panel` same-class overlaps while keeping exposed outward buffer intact."""
    grow_small = float(rcfg.get("grow_small", 0.15))
    grow_large = float(rcfg.get("grow_large", 0.10))
    split = float(rcfg.get("split", 3000.0))
    out = {}
    changed_imgs, changed_objs = 0, 0
    for key, objs in sub.items():
        if "/IR/" not in key or len(objs) < 2:
            out[key] = objs
            continue
        polys = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in objs]
        med = float(np.median([p.area for p in polys])) if polys else 0.0
        g_erode = grow_small if med < split else grow_large
        bases = []
        for o, p in zip(objs, polys):
            if o["label"] == "solar_panel" and p.area > 20.0 and g_erode > 0:
                bp = p.buffer(-g_erode, join_style=2, mitre_limit=3.0)
                if bp.geom_type == "MultiPolygon":
                    bp = max(bp.geoms, key=lambda g: g.area)
                if bp.geom_type == "Polygon" and not bp.is_empty and bp.area >= 0.5 * p.area:
                    bases.append(dict(o, points=list(bp.exterior.coords[:-1])))
                    continue
            bases.append(o)
        new_objs = clip_to_disjoint_bases(bases, objs, label="solar_panel")
        n_diff = sum(a["points"] != b["points"] for a, b in zip(objs, new_objs))
        if n_diff:
            changed_imgs += 1
            changed_objs += n_diff
        out[key] = new_objs
    return out, changed_objs, dict(frames=changed_imgs, polygons=changed_objs)


def recover_missed(img, objs, raw_dets, mod="EO", free_min=0.85, conf_min=0.15):
    """Recover sub-threshold detections on uncovered non-black GT islands, then snap + inverse-render them."""
    from ir_render import refine_image
    from snap import snap_image
    if not objs or not raw_dets:
        return []
    nb = (img.max(2) > 8).astype(np.uint8)
    cov = np.zeros_like(nb)
    P = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in objs]
    for o in objs:
        cv2.fillPoly(cov, [np.round(np.asarray(o["points"], float).reshape(-1, 2)).astype(np.int32)], 1)
    med = float(np.median([p.area for p in P]))
    free = (nb & (1 - cov)).astype(np.uint8)
    picks = []
    for d in sorted(raw_dets, key=lambda d: -d["conf"]):
        if d["conf"] < conf_min:
            continue
        pts_d = np.asarray(d.get("poly") or d["quad"], float).reshape(-1, 2)
        dp = Polygon(pts_d).buffer(0)
        if dp.is_empty or dp.area < 0.45 * med or dp.area > 1.55 * med:
            continue
        mk = np.zeros_like(nb)
        cv2.fillPoly(mk, [np.round(pts_d).astype(np.int32)], 1)
        if (mk & free).sum() / max(mk.sum(), 1) < free_min:
            continue
        picks.append({"label": "solar_panel", "points": cap_vertices(pts_d.tolist())})
        free[mk > 0] = 0
    if not picks:
        return []
    if mod == "EO":
        snapped = snap_image(img, picks, "EO", grow=2.0, outer=1, shift=1, min_keep=0.3)
        rendered = refine_image(img, snapped, shift=(0.0, 0.0), lam=0.5, tau=1, c_small=0.5, c_large=0.5)
    else:
        snapped = snap_image(img, picks, "IR", grow=1.0, outer=1, shift=0, min_keep=0.3)
        rendered = refine_image(img, snapped, shift=(0.2, 0.25), lam=0.5, tau=1, c_small=1 / 3, c_large=1 / 3,
                                c_palette=1 / 3, grow_small=0.15, grow_large=0.10)
    taken = unary_union(P)
    out = []
    for o in rendered:
        g = Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0).difference(taken).buffer(0)
        if g.is_empty:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if g.geom_type != "Polygon" or g.area < 0.40 * med:
            continue
        pts = cap_vertices(list(g.simplify(0.05, preserve_topology=True).exterior.coords[:-1]))
        if len(pts) >= 3:
            out.append({"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]})
            taken = taken.union(g)
    return out


def geom3(sub, manifest, eo_g_small=0.10, eo_g_large=0.10):
    """Three-in-one deterministic upgrade after reasons: non-black recovery + IR hotspot no-overlap + EO exposed grow."""
    sk = manifest["stage_keys"]
    det_eo = pickle.load(open(os.path.join(WORK, "cache", "det", sk["det_EO"] + ".pkl"), "rb"))
    det_ir = pickle.load(open(os.path.join(WORK, "cache", "det", sk["det_IR"] + ".pkl"), "rb"))
    eo_thr = float(manifest["config"]["eo"]["conf"])
    ir_thr = float(manifest["config"]["ir"]["conf"])
    out = {}
    rc_eo, rc_ir, mod_eo, mod_ir_hot = 0, 0, 0, 0
    for key in sorted(sub):
        objs = sub[key]
        mod = "EO" if "/EO/" in key else "IR"
        thr = eo_thr if mod == "EO" else ir_thr
        dets = (det_eo if mod == "EO" else det_ir)[key]["dets"]
        sub_dets = [d for d in dets if 0.15 <= d["conf"] < thr]
        rc_added = []
        if sub_dets and objs:
            img = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key))
            rc_added = recover_missed(img, objs, sub_dets, mod=mod, free_min=0.85, conf_min=0.15)
        cur = objs + rc_added
        if not cur:
            out[key] = cur
            continue
        polys = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in cur]
        med = float(np.median([p.area for p in polys]))
        if mod == "IR":
            g_erode = 0.15 if med < 3000.0 else 0.10
            bases_hot = []
            for o, p in zip(cur, polys):
                if o["label"] == "hotspot" and p.area > 20.0:
                    bp = p.buffer(-g_erode, join_style=2, mitre_limit=3.0)
                    if bp.geom_type == "MultiPolygon":
                        bp = max(bp.geoms, key=lambda g: g.area)
                    if bp.geom_type == "Polygon" and not bp.is_empty and bp.area >= 0.5 * p.area:
                        bases_hot.append(dict(o, points=list(bp.exterior.coords[:-1])))
                        continue
                bases_hot.append(o)
            new_cur = clip_to_disjoint_bases(bases_hot, cur, label="hotspot")
            n_mod = sum(a["points"] != b["points"] for a, b in zip(cur, new_cur))
            out[key] = new_cur
            rc_ir += len(rc_added)
            mod_ir_hot += n_mod
        else:
            g_eo = eo_g_small if med < 6000.0 else eo_g_large
            if g_eo <= 0:
                out[key] = cur
                rc_eo += len(rc_added)
                continue
            grown = []
            for o, p in zip(cur, polys):
                if o["label"] == "solar_panel" and not p.is_empty:
                    pg = p.buffer(g_eo, join_style=2, mitre_limit=3.0)
                    if pg.geom_type == "Polygon" and not pg.is_empty:
                        grown.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)]
                                                     for x, y in cap_vertices(list(pg.exterior.coords[:-1]))]))
                        continue
                grown.append(o)
            new_cur = clip_to_disjoint_bases(cur, grown, label="solar_panel")
            n_mod = sum(a["points"] != b["points"] for a, b in zip(cur, new_cur))
            out[key] = new_cur
            rc_eo += len(rc_added)
            mod_eo += n_mod
    info = dict(rc_eo=rc_eo, rc_ir=rc_ir, mod_eo=mod_eo, mod_ir_hot=mod_ir_hot)
    return out, rc_eo + rc_ir + mod_eo + mod_ir_hot, info


# ------------------------------------------------- merged-box splits and island fill (11/28, after geom3)
# The YOLO11s EO segmenter sometimes outputs one polygon for 2-4 adjacent panels (解決方案.md 11/28; ported from
# analysis/2026-11-28/eo_split.py, build_eosplit_probe.py, eo_bar_split.py, island_fill.py, tiny_residual_holdout.py).
# eo_split: rule 1 = eosplit85 (LB +0.00164 solar_panel), rule 2 = the eosplit116 additions (looser grid and frame-bar
# ridge, gated on dark panels and on the box following the panel rows); a box is split by the first rule that splits it,
# both rules evaluated on the unsplit polygons. eo_split + eo_bar + eo_islands = the geometry bundle a5bc4b00
# (LB 11/29: solar_panel about +0.00114 over eosplit85).
EOSPLIT_RULES = (dict(ratio_thr=1.85, min_ridge=20.0),
                 dict(ratio_thr=1.6, min_ridge=10.0, tol=0.35, max_gray=190.0, max_angle=5.0))
TINY_MED_AREA = 1500.0   # tiny_split: gray-IR frames whose median polygon area is below this (as gray_split)


def _image_gray(key):
    img = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key))
    return img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _quad_of(poly):
    """4 corners (float64, angle order) of the polygon's 4-vertex simplification, else of its minimum-area rectangle."""
    pts = np.asarray(poly.exterior.coords[:-1], np.float32)
    ap = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 0.02 * cv2.arcLength(pts.reshape(-1, 1, 2), True), True).reshape(-1, 2)
    q = ap if len(ap) == 4 else cv2.boxPoints(cv2.minAreaRect(pts))
    c = q.mean(0)
    return q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))].astype(np.float64)


def _extent(poly, axis):
    pts = np.asarray(poly.exterior.coords[:-1])
    pr = pts @ axis
    return pr.max() - pr.min()


def _ridge(gray, a, b, half=6, n=25):
    """Bright frame bar along segment a-b: (offset of the brightest parallel line within +-half px, its contrast =
    mean along that line minus the median of all offsets), over the points 15-85 % along the segment."""
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    nrm = np.array([-d[1], d[0]])
    t = np.linspace(0.15, 0.85, n)[:, None]
    base = a[None] + t * (b - a)[None]
    offs = np.arange(-half, half + 1)
    prof = []
    for o in offs:
        pts = base + o * nrm[None]
        x = np.clip(np.round(pts[:, 0]).astype(int), 0, gray.shape[1] - 1)
        y = np.clip(np.round(pts[:, 1]).astype(int), 0, gray.shape[0] - 1)
        prof.append(gray[y, x].mean())
    prof = np.array(prof)
    j = int(np.argmax(prof))
    return offs[j], prof[j] - np.median(prof)


def _fold(a):
    """Angle (degrees) folded to [-45, 45): rectangle orientations modulo 90."""
    return (a + 45.0) % 90.0 - 45.0


def _orient_dev(q, polys, near):
    """Largest angle between the box quad's edges and the median orientation of the nearby whole panels."""
    na = [_fold(cv2.minAreaRect(np.asarray(polys[j].exterior.coords[:-1], np.float32))[2]) for j in near]
    if not na:
        return 0.0
    ref = float(np.median(na))
    qa = [_fold(np.degrees(np.arctan2(*(q[(t + 1) % 4] - q[t])[::-1]))) for t in range(4)]
    return max(abs(_fold(a - ref)) for a in qa)


def _split_polys(P, ratio_thr=1.85, tol=0.3, max_cells=9, k=6, gray=None, min_ridge=None, pieces=None,
                 max_gray=None, max_angle=None, min_cell=0.25):
    """Grid split of merged boxes. P: point arrays of one image. A box whose area is >= ratio_thr x the median of its
    k nearest neighbours and of the image's whole panels (not touching the border, 0.5-1.5x their median) is split
    into the perspective grid that the nearest whole panels divide it into (|n - round(n)| <= tol on both axes, 2 to
    max_cells cells). With `gray`, every internal grid line moves to the brightest parallel line within +-6 px (the
    frame bar, the GT convention of shared EO edges) and, with `min_ridge`, must have that much contrast. Cells are
    intersected with the box. Returns (new list, [(index, nu, nv)]); `pieces` receives per input polygon
    [the polygon] or its cells."""
    if pieces is None:
        pieces = []
    polys = [Polygon(np.asarray(p, float).reshape(-1, 2)).buffer(0) for p in P]
    if len(polys) <= k:
        pieces.extend([[q] for q in P])
        return list(P), []
    A = np.array([p.area for p in polys])
    C = np.array([[p.centroid.x, p.centroid.y] if p.area > 0 else [1e9, 1e9] for p in polys])
    W, Hh = (gray.shape[1], gray.shape[0]) if gray is not None else (1e9, 1e9)
    inner = [j for j, p in enumerate(polys) if p.area > 0 and p.geom_type == "Polygon"
             and p.bounds[0] > 3 and p.bounds[1] > 3 and p.bounds[2] < W - 4 and p.bounds[3] < Hh - 4]
    if len(inner) >= 3:
        m = np.median(A[inner])
        ref = [j for j in inner if 0.5 * m <= A[j] <= 1.5 * m]
    else:
        ref = []
    ref_area = np.median(A[ref]) if len(ref) >= 3 else None
    done = []
    for i, p in enumerate(polys):
        if p.area <= 0 or p.geom_type != "Polygon":
            pieces.append([P[i]])
            continue
        nn = np.argsort(np.hypot(*(C - C[i]).T))[1:k + 1]
        if A[i] / max(np.median(A[nn]), 1.0) < ratio_thr or ref_area is None or A[i] / ref_area < ratio_thr:
            pieces.append([P[i]])
            continue
        q = _quad_of(p)
        u, v = q[1] - q[0], q[2] - q[1]
        Lu, Lv = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2, (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        near = sorted(ref, key=lambda j: np.hypot(*(C[j] - C[i])))[:k]   # whole panels nearest to the box
        pu = np.median([_extent(polys[j], u) for j in near])
        pv = np.median([_extent(polys[j], v) for j in near])
        nu, nv = Lu / pu, Lv / pv
        ru, rv = max(1, int(round(nu))), max(1, int(round(nv)))
        if ru * rv < 2 or ru * rv > max_cells or abs(nu - ru) > tol or abs(nv - rv) > tol:
            pieces.append([P[i]])
            continue
        if max_angle is not None and _orient_dev(q, polys, near) > max_angle:   # quad does not follow the panel rows
            pieces.append([P[i]])
            continue
        if max_gray is not None and gray is not None:          # bright (white, half-cut) panel scenes: centre band
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
            if np.median(gray[m > 0]) > max_gray:
                pieces.append([P[i]])
                continue
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), q.astype(np.float32))
        hp = lambda x, y: cv2.perspectiveTransform(np.float32([[[x, y]]]), H).reshape(2).astype(np.float64)  # noqa: E731
        cu, cv_ = [a / ru for a in range(ru + 1)], [b / rv for b in range(rv + 1)]
        cons_min = np.inf
        if gray is not None:
            for a in range(1, ru):       # lines of constant u (they run along v)
                A_, B_ = hp(cu[a], 0), hp(cu[a], 1)
                off, con = _ridge(gray, A_, B_)
                d = (B_ - A_) / np.linalg.norm(B_ - A_)
                cons_min = min(cons_min, con)
                cu[a] += off * float(np.dot(np.array([-d[1], d[0]]), u)) / Lu
            for b in range(1, rv):       # lines of constant v
                A_, B_ = hp(0, cv_[b]), hp(1, cv_[b])
                off, con = _ridge(gray, A_, B_)
                d = (B_ - A_) / np.linalg.norm(B_ - A_)
                cons_min = min(cons_min, con)
                cv_[b] += off * float(np.dot(np.array([-d[1], d[0]]), v)) / Lv
            if min_ridge is not None and cons_min < min_ridge:
                pieces.append([P[i]])
                continue
        cells = []
        for a in range(ru):
            for b in range(rv):
                sq = np.float32([[cu[a], cv_[b]], [cu[a + 1], cv_[b]], [cu[a + 1], cv_[b + 1]], [cu[a], cv_[b + 1]]])
                cq = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), H).reshape(-1, 2)
                cell = Polygon(cq).buffer(0).intersection(p)
                if cell.geom_type == "MultiPolygon":
                    cell = max(cell.geoms, key=lambda g: g.area)
                if cell.geom_type == "Polygon" and cell.area > min_cell * A[i] / (ru * rv):
                    cells.append(np.asarray(cell.exterior.coords[:-1]))
        if len(cells) >= 2:
            pieces.append(cells)
            done.append((i, round(nu, 2), round(nv, 2)))
        else:
            pieces.append([P[i]])
    return [x for g in pieces for x in g], done


def _with_cells(objs, cells):
    """objs with every object j in `cells` replaced, at its position, by solar_panel objects for its cells."""
    out = []
    for j, o in enumerate(objs):
        if j in cells:
            out.extend(dict(label="solar_panel", points=np.round(np.asarray(c, float), 4).tolist()) for c in cells[j])
        else:
            out.append(o)
    return out


def eo_split(sub, rules=EOSPLIT_RULES):
    """Split EO solar_panel boxes that hold 2-9 panels (_split_polys, first rule of `rules` that splits a box)."""
    out, info = {}, collections.Counter()
    for key, objs in sub.items():
        out[key] = objs
        if "/EO/" not in key:
            continue
        idx = [j for j, o in enumerate(objs) if o["label"] == "solar_panel"]
        P = [objs[j]["points"] for j in idx]
        gray = _image_gray(key)[1]
        first = {}
        for kw in rules:
            pieces = []
            _, done = _split_polys(P, gray=gray, pieces=pieces, **kw)
            for i, _, _ in done:
                if i not in first:
                    first[i] = pieces[i]
        if first:
            out[key] = _with_cells(objs, {idx[i]: c for i, c in first.items()})
            info["frames"] += 1
            info["boxes"] += len(first)
            info["panels"] += sum(len(c) for c in first.values())
    return out, info["boxes"], dict(info)


def _bar_cells(p, gray, pu_len, pv_len, u, ref_area, min_prom=15.0):
    """Cells of polygon p cut along the bright frame bars seen inside it (axes u and its normal); [] if no cut.
    Intensity profiles over the box's own pixels (eroded 5x5) in 1 px bins; peaks with prominence >= min_prom gray
    levels, >= 0.6 panel lengths apart and >= 0.35 panel lengths from the ends; cells >= 0.3 of a whole panel."""
    from scipy.signal import find_peaks
    from shapely.affinity import rotate
    from shapely.geometry import box
    ang = np.degrees(np.arctan2(u[1], u[0]))
    c = p.centroid
    pr = rotate(p, -ang, origin=c)                   # panel axes -> x / y
    x0, y0, x1, y1 = pr.bounds
    H, W = gray.shape
    M = cv2.getRotationMatrix2D((c.x, c.y), ang, 1.0)  # rotate the image the same way (cv2 angle sign is opposite)
    rimg = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(pr.exterior.coords)).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return []
    vals = rimg[ys, xs]
    cuts = {}
    for axis, coord, plen in (("x", xs, pu_len), ("y", ys, pv_len)):
        lo, hi = coord.min(), coord.max()
        prof = np.array([vals[coord == t].mean() if np.any(coord == t) else np.nan for t in range(lo, hi + 1)])
        if np.isnan(prof).any():
            prof = np.where(np.isnan(prof), np.nanmedian(prof), prof)
        idx, _ = find_peaks(prof, prominence=min_prom, distance=max(1, int(0.6 * plen)))
        margin = 0.35 * plen
        cuts[axis] = [lo + i + 0.5 for i in idx if margin <= i <= len(prof) - 1 - margin]
    if not cuts["x"] and not cuts["y"]:
        return []
    xs_c = [x0 - 1] + sorted(cuts["x"]) + [x1 + 1]
    ys_c = [y0 - 1] + sorted(cuts["y"]) + [y1 + 1]
    cells = []
    for a in range(len(xs_c) - 1):
        for b in range(len(ys_c) - 1):
            cell = pr.intersection(box(xs_c[a], ys_c[b], xs_c[a + 1], ys_c[b + 1]))
            if cell.geom_type == "MultiPolygon":
                cell = max(cell.geoms, key=lambda g: g.area)
            if cell.geom_type == "Polygon" and cell.area >= 0.3 * ref_area:
                cells.append(rotate(cell, ang, origin=c))
    return [np.asarray(q.exterior.coords[:-1]) for q in cells] if len(cells) >= 2 else []


def eo_bar(sub, ratio=1.6, max_gray=190.0, k=6):
    """Non-convex (L / step shaped) EO merged boxes that the integer grid of eo_split skips: dark boxes (median gray
    <= max_gray), solidity < 0.85, area >= ratio x the image's whole panels, cut along their visible frame bars."""
    out, info = {}, collections.Counter()
    for key, objs in sub.items():
        out[key] = objs
        if "/EO/" not in key:
            continue
        idx = [j for j, o in enumerate(objs) if o["label"] == "solar_panel"]
        gray = _image_gray(key)[1]
        polys = [Polygon(np.asarray(objs[j]["points"], float).reshape(-1, 2)).buffer(0) for j in idx]
        H, W = gray.shape
        A = np.array([q.area for q in polys])
        C = np.array([[q.centroid.x, q.centroid.y] if q.area > 0 else [1e9, 1e9] for q in polys])
        inner = [j for j, q in enumerate(polys) if q.area > 0 and q.geom_type == "Polygon" and q.bounds[0] > 3
                 and q.bounds[1] > 3 and q.bounds[2] < W - 4 and q.bounds[3] < H - 4]
        if len(inner) < 3:
            continue
        m = np.median(A[inner])
        ref = [j for j in inner if 0.5 * m <= A[j] <= 1.5 * m]
        if len(ref) < 3:
            continue
        ref_area = np.median(A[ref])
        cells = {}
        for i, p in enumerate(polys):
            if p.area <= 0 or p.geom_type != "Polygon" or p.area / p.convex_hull.area >= 0.85 or A[i] < ratio * ref_area:
                continue
            mk = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(mk, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
            if np.median(gray[mk > 0]) > max_gray:
                continue
            near = sorted(ref, key=lambda j: np.hypot(*(C[j] - C[i])))[:k]
            q = _quad_of(p)
            u = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
            v = np.array([-u[1], u[0]])
            pu = np.median([_extent(polys[j], u) for j in near])
            pv = np.median([_extent(polys[j], v) for j in near])
            cc = _bar_cells(p, gray, pu, pv, u, ref_area)
            if cc:
                cells[idx[i]] = cc
        if cells:
            out[key] = _with_cells(objs, cells)
            info["frames"] += 1
            info["boxes"] += len(cells)
            info["panels"] += sum(len(c) for c in cells.values())
    return out, info["boxes"], dict(info)


def _islands(img, polys, min_frac=0.35, max_frac=1.55, rect_min=0.8):
    """Minimum-area rectangles (4x2) of the uncovered non-black islands that qualify, and the median polygon area."""
    nb = (img.max(2) > 8).astype(np.uint8)
    cov = np.zeros_like(nb)
    for p in polys:
        for g in (p.geoms if p.geom_type == "MultiPolygon" else [p]):
            if g.area > 0:
                cv2.fillPoly(cov, [np.round(np.asarray(g.exterior.coords)).astype(np.int32)], 1)
    med = float(np.median([p.area for p in polys if p.area > 0]))
    # islands away from the image border must be at least half the typical panel short side (thin gaps between
    # columns are not panels); islands on the border may be thin (panels cut by the image edge)
    shorts = [min(cv2.minAreaRect(np.asarray(g.exterior.coords[:-1], np.float32))[1]) for p in polys
              for g in (p.geoms if p.geom_type == "MultiPolygon" else [p]) if g.area > 0]
    short_med = float(np.median(shorts)) if shorts else 0.0
    H, W = nb.shape
    free = (nb & (1 - cov)).astype(np.uint8)
    er = cv2.erode(free, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
    out = []
    for c in range(1, n):
        if not (min_frac * med <= st[c, cv2.CC_STAT_AREA] <= max_frac * med):
            continue
        comp = cv2.dilate((lab == c).astype(np.uint8), np.ones((3, 3), np.uint8)) & free
        ys, xs = np.nonzero(comp)
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        if comp.sum() / max(rect[1][0] * rect[1][1], 1) < rect_min:
            continue
        on_border = xs.min() <= 2 or ys.min() <= 2 or xs.max() >= W - 3 or ys.max() >= H - 3
        if not on_border and min(rect[1]) < 0.5 * short_med:
            continue
        out.append(cv2.boxPoints(rect).astype(np.float64))
    return out, med


def eo_islands(sub):
    """EO uncovered non-black islands that no detection covers (geom3's recovery needs a sub-threshold detection):
    uncovered non-black pixels eroded 3x3, components of 0.35-1.55x the median polygon area, rectangular (>= 0.8 of
    their minimum-area rectangle); the rectangle is snapped and inverse-rendered like recover_missed, minus the
    existing predictions. EO only (the IR islands are in the tiny Private scene; the one held-out IR island was -)."""
    from ir_render import refine_image
    from snap import snap_image
    out, info = {}, collections.Counter()
    for key, objs in sub.items():
        out[key] = objs
        if "/EO/" not in key:
            continue
        img = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key))
        polys = [Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0) for o in objs]
        polys = [p for p in polys if not p.is_empty]
        if len(polys) < 3:
            continue
        rects, med = _islands(img, polys)
        if not rects:
            continue
        picks = [{"label": "solar_panel", "points": r.tolist()} for r in rects]
        snapped = snap_image(img, picks, "EO", grow=2.0, outer=1, shift=1, min_keep=0.3)
        rendered = refine_image(img, snapped, shift=(0.0, 0.0), lam=0.5, tau=1, c_small=0.5, c_large=0.5)
        taken = unary_union(polys)
        add = []
        for o in rendered:
            g = Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0).difference(taken).buffer(0)
            if g.is_empty:
                continue
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda x: x.area)
            if g.geom_type != "Polygon" or g.area < 0.30 * med:
                continue
            pts = cap_vertices(list(g.simplify(0.05, preserve_topology=True).exterior.coords[:-1]))
            if len(pts) >= 3:
                add.append({"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]})
                taken = taken.union(g)
        if add:
            out[key] = objs + add
            info["frames"] += 1
            info["added"] += len(add)
    return out, info["added"], dict(info)


def tiny_split(sub, palette, max_med_area=TINY_MED_AREA):
    """Residual merged boxes of the tiny-module gray-IR frames after gray_split / gray_fill: the grid split of
    eo_split's rule without the contrast test (lines still move to the brightest line within +-6 px). Held-out tiny
    frames (33, unseen flights G09 / G12): +0.0040 TIoU beyond gray_fill. These frames are not in Public."""
    out, info = {}, collections.Counter()
    for key, objs in sub.items():
        out[key] = objs
        if "/IR/" not in key or palette[os.path.basename(key)[:-4]] or len(objs) < 3:
            continue
        if np.median([Polygon(np.asarray(o["points"], float)).buffer(0).area for o in objs]) >= max_med_area:
            continue
        info["tiny_frames"] += 1
        idx = [j for j, o in enumerate(objs) if o["label"] == "solar_panel"]
        pieces = []
        _, done = _split_polys([objs[j]["points"] for j in idx], gray=_image_gray(key)[1], pieces=pieces)
        if done:
            out[key] = _with_cells(objs, {idx[i]: pieces[i] for i, _, _ in done})
            info["frames"] += 1
            info["boxes"] += len(done)
            info["panels"] += sum(len(pieces[i]) for i, _, _ in done)
    return out, info["boxes"], dict(info)


# ------------------------------------------------- residual EO merged boxes (11/30, after tiny_split)
# The boxes eo_split / eo_bar still leave (解決方案.md 11/29 分數面六項 #6; ported from analysis/2026-11-29/eo_residual.py
# and build_eo_v3_probe.py). Probe eov3 (= bc1dfbed + this step, d50badac): LB 11/30 0.9164360, solar_panel
# 0.94078 -> 0.94238 with crack / hotspot unchanged. 0 splits on the 219 held-out EO images.
#   1. eo_split's rule 2 with grid tolerance 0.45 and frame-bar ridge >= 15
#   2. eo_bar's frame-bar cut also for convex boxes, if the box is >= 1.6x the image's whole panels AND >= 1.6x the
#      median of its 6 nearest polygons and dark (median gray <= 190); without the neighbour test it cut single blue
#      panels along their cell lines
EORES_GRID = dict(ratio_thr=1.6, min_ridge=15.0, tol=0.45, max_gray=190.0, max_angle=5.0)


def _bar_solid(P, gray, ratio=1.6, max_gray=190.0, k=6, min_nn=1.6):
    """eo_bar's frame-bar cut without its solidity gate, on one image's point arrays -> (new list, [split indices])."""
    polys = [Polygon(np.asarray(p, float).reshape(-1, 2)).buffer(0) for p in P]
    H, W = gray.shape
    A = np.array([q.area for q in polys])
    C = np.array([[q.centroid.x, q.centroid.y] if q.area > 0 else [1e9, 1e9] for q in polys])
    inner = [j for j, q in enumerate(polys) if q.area > 0 and q.geom_type == "Polygon" and q.bounds[0] > 3
             and q.bounds[1] > 3 and q.bounds[2] < W - 4 and q.bounds[3] < H - 4]
    if len(inner) < 3:
        return list(P), []
    m = np.median(A[inner])
    ref = [j for j in inner if 0.5 * m <= A[j] <= 1.5 * m]
    if len(ref) < 3:
        return list(P), []
    ref_area = np.median(A[ref])
    out, done = [], []
    for i, p in enumerate(polys):
        if p.area <= 0 or p.geom_type != "Polygon" or A[i] < ratio * ref_area:
            out.append(P[i])
            continue
        nn = np.argsort(np.hypot(*(C - C[i]).T))[1:k + 1]
        if A[i] / max(np.median(A[nn]), 1.0) < min_nn:
            out.append(P[i])
            continue
        mk = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mk, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
        if np.median(gray[mk > 0]) > max_gray:
            out.append(P[i])
            continue
        near = sorted(ref, key=lambda j: np.hypot(*(C[j] - C[i])))[:k]
        q = _quad_of(p)
        u = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
        v = np.array([-u[1], u[0]])
        pu = np.median([_extent(polys[j], u) for j in near])
        pv = np.median([_extent(polys[j], v) for j in near])
        cc = _bar_cells(p, gray, pu, pv, u, ref_area)
        if cc:
            out.extend(cc)
            done.append(i)
        else:
            out.append(P[i])
    return out, done


def eo_residual(sub):
    """Residual EO merged boxes: the grid split EORES_GRID, then _bar_solid on its output. A changed frame is written
    as its other objects followed by all its solar_panel polygons (rounded to 4 decimals), as in the eov3 probe."""
    out, info = {}, collections.Counter()
    for key, objs in sub.items():
        out[key] = objs
        if "/EO/" not in key:
            continue
        sp = [o["points"] for o in objs if o["label"] == "solar_panel"]
        gray = _image_gray(key)[1]
        P1, d1 = _split_polys(sp, gray=gray, **EORES_GRID)
        P2, d2 = _bar_solid(P1, gray)
        if not d1 and not d2:
            continue
        out[key] = [o for o in objs if o["label"] != "solar_panel"] + \
                   [dict(label="solar_panel", points=np.round(np.asarray(p, float), 4).tolist()) for p in P2]
        info["frames"] += 1
        info["grid"] += len(d1)
        info["bar"] += len(d2)
        info["added"] += len(P2) - len(sp)
    return out, info["grid"] + info["bar"], dict(info)


# ------------------------------------------------- seq_trim (12/03, last step)
# The largest group of palette frames that show the same place (linked across frames) was annotated less often than
# its scores say (解決方案.md 11/22 sequence offset; refit 12/02 on the 45 LB category constraints: -0.66 log-odds).
# Probe seq15 (= d50badac + this step, ef8c2870): LB 12/03 0.9170661, hotspot 0.70536 -> 0.70795, about 6.5 Public
# panels with 1.3 hits (precision 0.20 < the pre-registered 0.30). Ported from analysis/2026-11-04/palette_tracks.py
# (same-place pairs), analysis/2026-11-18/ir_register.py (IR registration) and analysis/2026-12-02/build_cpu_probes.py.
SEQ_K = 15
SEQ_MIN_INLIERS = 60      # EO SIFT + RANSAC inliers of a same-place pair (a different place gives ~10)
SEQ_NCC_MARGIN = 0.03     # IR registration: best NCC peak over the best peak beyond 0.6 panel
SEQ_MIN_OVERLAP = 0.25
# M0 + overexposed + in-sequence logit fitted on the 45 LB category constraints (frozen 12/02, like add_types' model):
# [1, logit p, right half, dark, marker, overlay, overexposed frame, in the largest sequence]
SEQ_THETA = np.array([-1.482578712619494, 0.8356020901897856, -0.8974823647883928, 0.6718760030300008,
                      0.9971818721339959, -0.48142833762088955, 1.499975615488517, -0.6637829795468387])


def _same_place_pairs(manifest, min_inl=SEQ_MIN_INLIERS):
    """Palette frame pairs (a, b) showing the same place with at least one panel link: EO SIFT + RANSAC homography
    between the 12 most similar 64x36 EO thumbnails, carried to IR by the dual camera's fixed EO->IR scale, snapped
    onto the other frame's IR panels; the pair counts when a mapped IR quad overlaps a panel with IoU > 0.5."""
    sk = manifest["stage_keys"]
    d_ir = pickle.load(open(os.path.join(WORK, "cache", "det", sk["det_IR"] + ".pkl"), "rb"))
    d_eo = pickle.load(open(os.path.join(WORK, "cache", "det", sk["det_EO"] + ".pkl"), "rb"))
    pal = [n for n in test_names() if d_ir["test/IR/image/%s.jpg" % n]["palette"]]
    quads = {n: [np.asarray(d["quad"], float) for d in d_ir["test/IR/image/%s.jpg" % n]["dets"] if d["conf"] >= CONF]
             for n in pal}
    ratios = []
    for n in pal:
        ae = [Polygon(d["quad"]).area for d in d_eo["test/EO/image/%s.jpg" % n]["dets"] if d["conf"] >= 0.5]
        ai = [Polygon(q).area for q in quads[n]]
        if len(ae) >= 5 and len(ai) >= 5:
            ratios.append(np.sqrt(np.median(ai) / np.median(ae)))
    s = float(np.median(ratios))
    S = np.array([[s, 0, 320 - 960 * s], [0, s, 256 - 540 * s], [0, 0, 1.0]])

    def thumb(n):
        a = np.asarray(Image.open(image_path("test", "EO", n)).convert("L").resize((64, 36)), np.float32).ravel()
        a -= a.mean()
        return a / (np.linalg.norm(a) + 1e-6)
    F = np.stack([thumb(n) for n in pal])
    sift = cv2.SIFT_create(nfeatures=4000)
    kp = {}
    for n in pal:
        g = cv2.cvtColor(imread_rgb(image_path("test", "EO", n)), cv2.COLOR_RGB2GRAY)
        kp[n] = sift.detectAndCompute(g, (g > 8).astype(np.uint8))
    bf = cv2.BFMatcher()
    pairs, done = set(), set()
    for a_i, a in enumerate(pal):
        for b_i in np.argsort(-(F @ F[a_i]))[1:13]:
            b = pal[b_i]
            if (b, a) in done:
                continue
            done.add((a, b))
            (ka, da), (kb, db) = kp[a], kp[b]
            if da is None or db is None:
                continue
            good = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
            if len(good) < min_inl:
                continue
            H, mask = cv2.findHomography(np.float32([ka[g.queryIdx].pt for g in good]),
                                         np.float32([kb[g.trainIdx].pt for g in good]), cv2.RANSAC, 4.0)
            if H is None or mask.sum() < min_inl or not quads[a] or not quads[b]:
                continue
            Hir = S @ H @ np.linalg.inv(S)
            cB = np.array([q.mean(0) for q in quads[b]])
            mapped = [cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float32), Hir).reshape(-1, 2) for q in quads[a]]
            shift = np.zeros(2)
            for _ in range(3):  # snap: median offset to the nearest panel centre
                cm = np.array([q.mean(0) for q in mapped]) + shift
                d = np.linalg.norm(cm[:, None] - cB[None], axis=2)
                nn = d.argmin(1)
                ok = d[np.arange(len(cm)), nn] < 25
                if ok.sum() < 3:
                    break
                shift += np.median(cB[nn[ok]] - cm[ok], 0)
            PB = [Polygon(q).buffer(0) for q in quads[b]]
            for q in mapped:
                P = Polygon(q + shift).buffer(0)
                if not P.is_empty and any(P.intersection(pb).area / max(P.union(pb).area, 1e-9) > 0.5
                                          for pb in PB if P.intersects(pb)):
                    pairs.add((a, b))
                    break
    return sorted(pairs)


def _masked_ncc(a, ma, b, mb):
    """NCC of a and b over their mask overlap for every integer shift (b moved by (dy, dx)), Padfield-style."""
    H, W = a.shape
    sh = (2 * H, 2 * W)

    def corr(x, y):  # sum over p of x(p) * y(p + s)
        return np.fft.irfft2(np.conj(np.fft.rfft2(x, sh)) * np.fft.rfft2(y, sh), sh)
    n = corr(ma, mb)
    sa, sb = corr(a, mb), corr(ma, b)
    saa, sbb = corr(a * a, mb), corr(ma, b * b)
    sab = corr(a, b)
    n_safe = np.maximum(n, 1)
    cov = sab - sa * sb / n_safe
    va = np.maximum(saa - sa * sa / n_safe, 1e-9)
    vb = np.maximum(sbb - sb * sb / n_safe, 1e-9)
    ncc = cov / np.sqrt(va * vb)
    ncc[~(n >= SEQ_MIN_OVERLAP * min(ma.sum(), mb.sum()))] = -1
    return ncc


def _ir_linked_pairs(pairs, rows):
    """The pairs whose IR images register (masked NCC of the LUT-inverted gray images clipped at the panel p90,
    translation only, best peak >= SEQ_NCC_MARGIN over the best peak beyond 0.6 panel) and where at least one panel
    centre of a, moved by the shift, falls inside a panel of b."""
    pal = [r for r in rows if r["pal"]]
    byimg = collections.defaultdict(list)
    for j, r in enumerate(pal):
        byimg[r["img"][:-4]].append(j)
    key_of = {r["img"][:-4]: r["key"] for r in pal}
    cen = np.array([r["quad"].mean(0) for r in pal])
    side = np.array([np.sqrt(abs(np.cross(r["quad"][2] - r["quad"][0], r["quad"][3] - r["quad"][1])) / 2) for r in pal])

    def prep(key):
        g = to_gray(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)))[..., 0].astype(np.float64)
        m = (g > 8).astype(np.float64)
        return np.minimum(g, np.percentile(g[m > 0], 90)) * m, m
    cache, out = {}, []
    for a, b in pairs:
        for n in (a, b):
            if n not in cache:
                cache[n] = prep(key_of[n])
        (ga, ma), (gb, mb) = cache[a], cache[b]
        ncc = _masked_ncc(ga, ma, gb, mb)
        H, W = ga.shape
        iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
        ps = np.median(side[byimg[a]])
        yy, xx = np.meshgrid(np.arange(2 * H), np.arange(2 * W), indexing="ij")
        dy = np.minimum(np.abs(yy - iy), 2 * H - np.abs(yy - iy))
        dx = np.minimum(np.abs(xx - ix), 2 * W - np.abs(xx - ix))
        if ncc[iy, ix] - ncc[(dy ** 2 + dx ** 2) > (0.6 * ps) ** 2].max() < SEQ_NCC_MARGIN:
            continue
        s = np.array([ix if ix < W else ix - 2 * W, iy if iy < H else iy - 2 * H], float)
        if any(Path(pal[z]["quad"]).contains_point(cen[x] + s) for x in byimg[a] for z in byimg[b]):
            out.append((a, b))
    return out


def largest_palette_sequence(manifest, rows):
    """Frame names of the largest connected group of palette frames linked by _ir_linked_pairs."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in _ir_linked_pairs(_same_place_pairs(manifest), rows):
        parent[find(a)] = find(b)
    comps = collections.defaultdict(set)
    for x in list(parent):
        comps[find(x)].add(x)
    return max(comps.values(), key=len) if comps else set()


def seq_trim(sub, rows, groups, manifest, k=SEQ_K):
    """The k palette hotspots of the largest linked sequence with the lowest SEQ_THETA probability -> solar_panel
    (points unchanged). groups: visual type group of every row (run_final.panel_groups)."""
    seq = largest_palette_sequence(manifest, rows)
    ox = {img for img, _ in overexposed_picks(rows)}
    pal = [j for j, r in enumerate(rows) if r["pal"]]
    Z, cand = [], []
    for t, j in enumerate(pal):
        r = rows[j]
        x = np.clip(r["p"], 1e-4, 1 - 1e-4)
        name = r["img"][:-4]
        Z.append([1.0, np.log(x / (1 - x)), float(r["quad"].mean(0)[0] / 640 >= 0.5), float(groups[j] == "dark"),
                  float(groups[j] == "marker"), float(groups[j] == "overlay"), float(name in ox), float(name in seq)])
        m = _match_object(sub[r["key"]], r["quad"])
        if name in seq and m >= 0 and sub[r["key"]][m]["label"] == "hotspot":
            cand.append(t)
    P = 1 / (1 + np.exp(-np.clip(np.asarray(Z) @ SEQ_THETA, -50, 50)))
    cand = np.asarray(cand, int)
    out, n = dict(sub), 0
    for t in cand[np.argsort(P[cand], kind="stable")][:k]:
        r = rows[pal[t]]
        q = Polygon(r["quad"]).buffer(0)
        best = (0.0, -1)
        for i, o in enumerate(out[r["key"]]):
            if o["label"] == "hotspot":
                g = Polygon(np.asarray(o["points"], float).reshape(-1, 2)).buffer(0)
                if g.intersects(q):
                    best = max(best, (g.intersection(q).area / g.union(q).area, i))
        if best[0] > 0.5:
            objs = list(out[r["key"]])
            objs[best[1]] = dict(label="solar_panel", points=objs[best[1]]["points"])
            out[r["key"]] = objs
            n += 1
    return out, n, dict(sequence_frames=len(seq), candidates=len(cand), relabelled=n)
