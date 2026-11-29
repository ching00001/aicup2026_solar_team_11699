# -*- coding: utf-8 -*-
"""Offline scorer following the official evaluation kit (evaluation_kit/author-kit_1012/README.md, sections 3.1 and
5-8). Score = 0.7 * F1_TIoU + 0.3 * F1_TEXT.

  polygons (3.1)  2 points = the axis-aligned rectangle they span; a polygon shapely calls invalid is repaired with
                  buffer(0); area 0 after that = invalid polygon: overlaps nothing, is never paired, still counted.
  F1_TIoU  (5)    per class and image: r(g) = IoU(g, p) x inter / area(g), p = the prediction with the largest
                  intersection (ties: earlier in the submission); s(p) = IoU(p, g) x (1 - o), g = the GT with the
                  largest intersection (ties: earlier GT), o = share of p inside other GTs of the class but not in g;
                  predictions that picked the same GT keep only the highest s (ties: the earlier one), the others
                  score 0 but stay in the count. R_c = sum r / #GT and P_c = sum s / #predictions over the whole
                  set; F1_TIoU = mean F1_c over the classes that have a GT or a prediction.
  pairs    (6)    same class, IoU >= 0.5, one-to-one, greedy by IoU descending (ties: GT order, then submission order).
  F1_TEXT  (7)    s = BERTScore F1 (bert-base-chinese, layer 8, zh baseline rescale, no idf) of the paired
                  prediction's stripped reason against every reference of the GT's cause category, best reference;
                  blank reason s = 0. m_k = mean s over the paired GTs of category k; raw = harmonic mean of m_k over
                  the categories of the GT set (0 if one has no pair or m_k <= 0); F1_TEXT = clip((raw - .3) / .4).
                  The cause categories and their references are not public. Locally a GT's category is
                  family(label, reason) (the training reason families, as in analysis/2026-11-17/text_private_risk.py)
                  and its references are the distinct GT reasons of that family in the evaluated set (the hidden
                  references contain the training sentences, 11/03).

metric="legacy" is the scorer used before 11/18 (TIoU-paper style: one-to-one matching on IoU > 0.5 in GT order,
1 % tolerance on the uncovered / outside fractions, mean raw BERTScore over the matched pairs); the October analysis
scripts were run with it, and `match` (its matching) is kept for them. On the kit's worked example (section 5) the
legacy scorer gives crack 0.29091 and the official one 0.4346: the official metric gives partial credit to every
overlap (merged or split polygons, IoU < 0.5), the legacy one none.

    python evaluate.py --pred work/pred_val.json            # GT = val split
    python evaluate.py --selftest                           # the kit's worked examples (sections 5 and 7.5)
"""
import argparse
import collections
import json
import os

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from common import MODS, WORK, load_shapes, poly, sub_key

CLASSES = ("solar_panel", "hotspot", "crack")
ANOM = ("hotspot", "crack")
_SCORER = {}


def get_scorer(rescale=False):
    if rescale not in _SCORER:
        from bert_score import BERTScorer
        _SCORER[rescale] = BERTScorer(lang="zh", rescale_with_baseline=rescale)
    return _SCORER[rescale]


def bert_f1(cands, refs, rescale=False):
    if not cands:
        return np.zeros(0)
    _, _, f = get_scorer(rescale).score(cands, refs, batch_size=64)
    return f.numpy()


def kit_scorer():
    """BERTScore with the kit's settings (section 7.3)."""
    if "kit" not in _SCORER:
        from bert_score import BERTScorer
        _SCORER["kit"] = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
    return _SCORER["kit"]


def gt_for(names, split="train"):
    return {sub_key(split, m, n): load_shapes(m, n) for n in names for m in MODS}


def expand_two_point(pts):
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return pts


# ------------------------------------------------------------------------------------------------ official
def to_poly(points):
    """Kit section 3.1: the polygon of a points array, or None for an invalid polygon (area 0 after repair)."""
    pts = expand_two_point(points)
    if len(pts) < 3:
        return None
    g = Polygon(pts)
    if not g.is_valid:
        g = g.buffer(0)
    return g if g.area > 0 else None


def score_image(preds, gts, thr=0.5):
    """One image and class (lists of points arrays). Returns (sum r(g), #GT, sum s(p), #predictions, pairs) with
    pairs = [(prediction index, GT index, IoU)] of section 6."""
    P, G = [to_poly(p) for p in preds], [to_poly(g) for g in gts]
    inter = np.zeros((len(P), len(G)))
    for i, p in enumerate(P):
        if p is None:
            continue
        for j, g in enumerate(G):
            if g is not None and p.intersects(g):
                inter[i, j] = p.intersection(g).area          # "overlap" = intersection area > 0
    iou = np.zeros_like(inter)
    for i, j in zip(*np.nonzero(inter > 0)):
        iou[i, j] = inter[i, j] / (P[i].area + G[j].area - inter[i, j])
    sr = 0.0
    for j, g in enumerate(G):
        if len(P) and inter[:, j].max() > 0:
            i = int(np.argmax(inter[:, j]))                 # largest intersection, ties: earlier prediction
            sr += iou[i, j] * inter[i, j] / g.area
    s = np.zeros(len(P))
    gstar = np.full(len(P), -1)
    for i, p in enumerate(P):
        if len(G) and inter[i].max() > 0:
            j = int(np.argmax(inter[i]))                    # ties: earlier GT
            others = [G[k] for k in np.nonzero(inter[i] > 0)[0] if k != j]
            o = p.intersection(unary_union(others)).difference(G[j]).area / p.area if others else 0.0
            s[i] = iou[i, j] * (1 - o)
            gstar[i] = j
    for j in set(gstar[gstar >= 0].tolist()):               # duplicates: keep the best s, ties: the earlier one
        idx = np.nonzero(gstar == j)[0]
        keep = idx[int(np.argmax(s[idx]))]
        s[idx[idx != keep]] = 0.0
    cand = sorted((-iou[i, j], j, i) for i, j in zip(*np.nonzero(iou >= thr)))
    used_p, used_g, pairs = set(), set(), []
    for niou, j, i in cand:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((int(i), int(j), -niou))
    return sr, len(G), float(s.sum()), len(P), pairs


def family(label, reason):
    """Local stand-in for the hidden cause category: the training reason family (text_private_risk.py, 11/17)."""
    s = reason or ""
    if label == "crack":
        return "EO crack / surface" if ("表面" in s and "破裂" not in s and "破損" not in s and "板" not in s) else "EO crack / board"
    if "二極體" in s:
        return "IR hot / diode"
    if "隱裂" in s or "微裂" in s or ("電性" in s and "破" not in s):
        return "IR hot / latent"
    return "IR hot / board"


def text_f1(scores_by_cat, categories):
    """Kit section 7.5. scores_by_cat: {category: [s of its paired GTs]}; categories: every category of the GT set.
    Returns (raw, F1_TEXT, {category: m_k or None})."""
    if not categories:
        return 0.0, 0.0, {}
    m = {k: (float(np.mean(scores_by_cat[k])) if scores_by_cat.get(k) else None) for k in categories}
    raw = 0.0 if any(v is None or v <= 0 for v in m.values()) else len(m) / sum(1.0 / v for v in m.values())
    return raw, min(max((raw - 0.30) / 0.40, 0.0), 1.0), m


def kit_scores(reasons, refs):
    """Section 7.2: s of each reason against its list of references (blank reason or non-finite score: 0)."""
    out = np.zeros(len(reasons))
    idx = [k for k, r in enumerate(reasons) if isinstance(r, str) and r.strip()]
    if idx:
        _, _, f = kit_scorer().score([reasons[k].strip() for k in idx], [refs[k] for k in idx], batch_size=64)
        f = f.numpy()
        out[idx] = np.where(np.isfinite(f), f, 0.0)
    return out


def evaluate(pred, gt, thr=0.5, text=True, rescale=False, verbose=True, metric="official", category=family):
    """Score `pred` on the images of `gt` (both {image key: [objects]}). metric="legacy": the pre-11/18 scorer."""
    if metric == "legacy":
        return _evaluate_legacy(pred, gt, thr, text, rescale, verbose)
    st = {c: np.zeros(5) for c in CLASSES}                  # #GT, #pred, sum r, sum s, #pairs
    paired, refs = [], collections.defaultdict(set)         # paired: (reason, category, class)
    for key, gts in gt.items():
        preds = pred.get(key, [])
        for c in CLASSES:
            pc = [p for p in preds if p["label"] == c]
            gc = [g for g in gts if g["label"] == c]
            sr, ng, ss, npr, pairs = score_image([p["points"] for p in pc], [g["points"] for g in gc], thr)
            st[c] += [ng, npr, sr, ss, len(pairs)]
            if c in ANOM:
                for g in gc:
                    r = (g.get("reason") or "").strip()
                    refs[category(c, g.get("reason"))].update([r] if r else [])
                for i, j, _ in pairs:
                    paired.append((pc[i].get("reason"), category(c, gc[j].get("reason")), c))
    tiou, f1 = {}, {}
    for c, (ng, nd, sr, ss, npair) in st.items():
        r = sr / ng if ng else 0.0
        p = ss / nd if nd else 0.0
        tiou[c] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        f1[c] = 2 * npair / (ng + nd) if ng + nd else 0.0
    active = [c for c in CLASSES if st[c][0] or st[c][1]]
    s_loc = float(np.mean([tiou[c] for c in active])) if active else 0.0
    res = {"S_loc": s_loc, "TIoU": tiou, "F1": f1, "stats": st}
    if text:
        s = kit_scores([x[0] for x in paired], [sorted(refs[x[1]]) for x in paired])
        by_cat = collections.defaultdict(list)
        for v, (_, k, _) in zip(s, paired):
            by_cat[k].append(float(v))
        raw, f1_text, m = text_f1(by_cat, sorted(refs))
        res.update(raw=raw, F1_TEXT=f1_text, m=m, S_text=f1_text, Score=0.7 * s_loc + 0.3 * f1_text)
        for c in ANOM:
            sc = [v for v, x in zip(s, paired) if x[2] == c]
            res["S_text_" + c] = float(np.mean(sc)) if sc else 0.0
    if verbose:
        print("F1_TIoU {:.4f} | ".format(s_loc) + " | ".join(
            "{} TIoU {:.4f} (pairs@.5 F1 {:.4f}, gt {:.0f} pred {:.0f} pairs {:.0f})".format(
                c, tiou[c], f1[c], st[c][0], st[c][1], st[c][4]) for c in CLASSES))
        if text:
            print("F1_TEXT {:.4f} (raw {:.4f}; category means {}) | Score {:.4f}".format(
                res["F1_TEXT"], raw, {k: None if v is None else round(v, 4) for k, v in m.items()}, res["Score"]))
    return res


# ------------------------------------------------------------------------------------------------ legacy
def _f(x):
    return 1.0 if x <= 0.01 else 1.0 - x


def match(preds, gts, thr=0.5):
    """Legacy TIoU-paper matching (not the kit's section 5; kept for the October analysis scripts): one-to-one in GT
    order on IoU > thr. Returns list of (pi, gi, iou, tiou_recall, tiou_precision)."""
    if not preds or not gts:
        return []
    P = [poly(p["points"]) if len(p["points"]) >= 3 else None for p in preds]
    G = [poly(g["points"]) for g in gts]
    used_p, out = set(), []
    for j, g in enumerate(G):
        for i, p in enumerate(P):
            if i in used_p or p is None or p.area <= 0 or not p.intersects(g):
                continue
            inter = p.intersection(g).area
            union = p.area + g.area - inter
            iou = inter / (union + 1e-9)
            if iou <= thr:
                continue
            ct = (g.area - inter) / g.area
            others = [G[k] for k in range(len(G)) if k != j and G[k].intersects(p)]
            ot = 0.0
            if others:
                ou = unary_union(others)
                ot = p.intersection(ou).area - p.intersection(g).intersection(ou).area
                ot = ot if ot > 1e-10 else 0.0
            out.append((i, j, iou, inter * _f(ct) / union, inter * _f(ot / p.area) / union))
            used_p.add(i)
            break
    return out


def _evaluate_legacy(pred, gt, thr=0.5, text=True, rescale=False, verbose=True):
    # per class: n_gt, n_det, n_match, sum_tiou_recall, sum_tiou_precision, sum_iou
    st = {c: np.zeros(6) for c in CLASSES}
    pairs = []  # (pred_reason, gt_reason, cls)
    for key, gts in gt.items():
        preds = [dict(p, points=expand_two_point(p["points"])) for p in pred.get(key, [])]
        for c in CLASSES:
            pc = [p for p in preds if p["label"] == c]
            gc = [g for g in gts if g["label"] == c]
            m = match(pc, gc, thr)
            st[c] += [len(gc), len(pc), len(m), sum(x[3] for x in m), sum(x[4] for x in m), sum(x[2] for x in m)]
            if c in ANOM:
                for i, j, *_ in m:
                    pairs.append(((pc[i].get("reason") or "").strip(), gc[j]["reason"] or "", c))
    tiou, f1 = {}, {}
    for c, (ng, nd, nm, sr, sp, _) in st.items():
        r = sr / ng if ng else 1.0
        p = sp / nd if nd else (1.0 if ng == 0 else 0.0)
        tiou[c] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        f1[c] = 2 * nm / (ng + nd) if ng + nd else 1.0
    s_loc = float(np.mean([tiou[c] for c in CLASSES]))
    res = {"S_loc": s_loc, "TIoU": tiou, "F1": f1, "stats": st}
    if text:
        nonempty = [i for i, p in enumerate(pairs) if p[0]]
        scores = np.zeros(len(pairs))
        if nonempty:
            scores[nonempty] = bert_f1([pairs[i][0] for i in nonempty], [pairs[i][1] for i in nonempty], rescale)
        res["S_text"] = float(scores.mean()) if len(pairs) else 0.0
        for c in ANOM:
            sc = [s for s, p in zip(scores, pairs) if p[2] == c]
            res["S_text_" + c] = float(np.mean(sc)) if sc else 0.0
        res["Score"] = 0.7 * s_loc + 0.3 * res["S_text"]
    if verbose:
        print("F1_TIoU {:.4f} | ".format(s_loc) + " | ".join(
            "{} TIoU {:.4f} (F1@.5 {:.4f}, gt {:.0f} det {:.0f} tp {:.0f}, mIoU {:.3f})".format(
                c, tiou[c], f1[c], st[c][0], st[c][1], st[c][2], st[c][5] / max(st[c][2], 1)) for c in CLASSES))
        if text:
            print("S_text {:.4f} (hotspot {:.4f}, crack {:.4f}, n={}) | Score {:.4f}".format(
                res["S_text"], res["S_text_hotspot"], res["S_text_crack"], len(pairs), res["Score"]))
    return res


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    """The kit README's worked examples: section 5 (crack 0.4346; 0.364 with one more invalid polygon) and the four
    cases of section 7.5 (F1_TEXT 0.5625, 0, 0, 0). Also prints the legacy value of the section-5 example."""
    rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y1]]  # noqa: E731  (2-point rectangle, section 3.1)
    key = "test/EO/image/x.jpg"
    # GT as 4-point polygons: the legacy scorer only expands 2-point predictions (training GT are polygons)
    gt = {key: [dict(label="crack", points=expand_two_point(rect(0, 0, 10, 10)), reason="a"),
                dict(label="crack", points=expand_two_point(rect(20, 0, 30, 10)), reason="a")]}
    preds = [dict(label="crack", points=rect(0, 0, 10, 8)), dict(label="crack", points=rect(0, 0, 10, 5)),
             dict(label="crack", points=rect(5, 0, 30, 10))]
    a = evaluate({key: preds}, gt, text=False, verbose=False)["TIoU"]["crack"]
    b = evaluate({key: preds + [dict(label="crack", points=[[0, 0], [1, 1], [2, 2]])]}, gt, text=False, verbose=False)["TIoU"]["crack"]
    leg = evaluate({key: preds}, gt, text=False, verbose=False, metric="legacy")["TIoU"]["crack"]
    print("section 5: crack %.4f (kit 0.4346) | with an invalid polygon %.4f (kit 0.364) | legacy scorer %.5f" % (a, b, leg))
    ok = abs(a - 0.4346) < 5e-5 and abs(b - 0.364) < 5e-4
    A = [0.80, 0.60, 0.0]
    cases = [({"A": A, "B": [0.70, 0.50]}, 0.5625), ({"A": A}, 0.0), ({"A": A, "B": [0.10, -0.20]}, 0.0), ({"A": A, "B": [0.20, 0.20]}, 0.0)]
    got = [text_f1(sc, ["A", "B"])[1] for sc, _ in cases]
    print("section 7.5: F1_TEXT %s (kit 0.5625, 0, 0, 0)" % ", ".join("%.4f" % v for v in got))
    ok = ok and all(abs(g - e) < 1e-9 for g, (_, e) in zip(got, cases))
    print("self-test", "OK" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--rescale", action="store_true", help="legacy only: BERTScore with baseline rescaling")
    ap.add_argument("--legacy", action="store_true", help="the pre-11/18 scorer (TIoU-paper matching)")
    ap.add_argument("--selftest", action="store_true", help="check against the kit README's worked examples")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
        names = json.load(f)[args.split]
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)
    evaluate(pred, gt_for(names), args.thr, rescale=args.rescale, metric="legacy" if args.legacy else "official")


if __name__ == "__main__":
    main()
