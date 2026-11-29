# -*- coding: utf-8 -*-
"""Config-driven inference with content-addressed caching (used by run_infer.py).

Every stage result is stored as work/cache/<stage>/<key>.<ext>, where <key> hashes everything the
result depends on: the stage's settings, the weight files (sha256), the upstream results, the
source code of the stage and its helper modules, and the library versions. Changing any of them
yields a new key, so a stale result is never reused; an unchanged stage is simply loaded. Each
result has a <key>.meta.json next to it recording what it was computed from (provenance).

Stages
  det    panel segmentation, per modality                       {key: {dets: [quad, poly, conf], palette}}
  cls    panel scores, per modality and classifier checkpoint   {key: float32 array, one per det}
         (ir.palette_contrast: the palette IR images are re-scored with aligned contrast, ir_contrast.py)
  make   counts / thresholds / reason sentences -> submission   dict (json)
  jb     (ir.jb_extra, experiment) junction-box / other blob strength per palette IR detection
         {key: float32 (n, 2)}; the panels ir_jb.select_extra picks are relabelled hotspot before snap
  snap   snap polygons to the non-black image region            dict (json)
  vlm    P(yes) of every gray-IR hotspot, per VLM               list (json)
followed by the (cheap, uncached) selection of the gray hotspots the VLMs rank highest.
reasons.hotspot_gray (optional) replaces the reason of the gray-IR hotspots at the very end.
"""
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import os
import pickle
import sys
import time

import numpy as np
import yaml

from common import ROOT, TEST_DIR, WORK, cap_vertices, crop_quad, fit_quad, image_path, imread_rgb, sub_key, test_names

CACHE = os.path.join(WORK, "cache")
SRC = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------- config
def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    """YAML config; `base: <file>` inherits another config (dicts merge, lists are replaced);
    overrides like "ir.count_palette=1205" are applied last. `name` defaults to the file stem."""
    with open(path, encoding="utf-8") as f:
        own = yaml.safe_load(f) or {}
    cfg = dict(own)
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(load_config(os.path.join(os.path.dirname(os.path.abspath(path)), base)), cfg)
    cfg["name"] = own.get("name") or os.path.splitext(os.path.basename(path))[0]
    for ov in overrides:
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg


def rpath(p):
    """Config paths are relative to the repository root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# ----------------------------------------------------------------------------------- fingerprints
FP_MEMO = os.path.join(CACHE, "fingerprints.json")


def file_sha(path):
    """sha256 of a weight file, memoised by (path, size, mtime)."""
    path = os.path.abspath(path)
    st = os.stat(path)
    try:
        with open(FP_MEMO, encoding="utf-8") as f:
            memo = json.load(f)
    except (OSError, ValueError):
        memo = {}
    k = "{}|{}|{}".format(path, st.st_size, st.st_mtime_ns)
    if k not in memo:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        memo[k] = h.hexdigest()
        os.makedirs(CACHE, exist_ok=True)
        with open(FP_MEMO, "w", encoding="utf-8") as f:
            json.dump(memo, f, indent=0)
    return memo[k]


def model_dir_fp(path):
    """VLM folders are large: hash config.json plus the name and size of every file.
    A Hugging Face id (no local folder) stands for itself."""
    if not os.path.isdir(path):
        return path
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(path)):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            h.update("{}|{}".format(os.path.relpath(p, path).replace("\\", "/"), os.path.getsize(p)).encode())
            if fn == "config.json":
                with open(p, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()


def code_fp(fn, modules, objs=()):
    """Source of the stage function, of the helper functions/classes in `objs`, plus the full text of
    the helper modules it relies on."""
    h = hashlib.sha256(inspect.getsource(fn).encode())
    for o in objs:
        h.update(inspect.getsource(o).encode())
    for m in modules:
        with open(os.path.join(SRC, m), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def versions(*pkgs):
    out = {}
    for p in pkgs:
        try:
            out[p] = __import__(p).__version__
        except Exception:  # noqa: BLE001 - a missing package is recorded as None
            out[p] = None
    return out


# ----------------------------------------------------------------------------------------- cache
def _key(stage, spec):
    blob = json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256((stage + "|" + blob).encode("utf-8")).hexdigest()[:20]


def cached(stage, spec, compute, fmt="pkl", elapsed=None):
    """Load the result for (stage, spec) or compute and store it. Returns (value, key).
    elapsed: seconds to record when compute() only hands over a result computed elsewhere."""
    k = _key(stage, spec)
    d = os.path.join(CACHE, stage)
    path = os.path.join(d, "{}.{}".format(k, fmt))
    if os.path.exists(path):
        log("  [cache] {} {}".format(stage, k))
        if fmt == "pkl":
            with open(path, "rb") as f:
                return pickle.load(f), k
        with open(path, encoding="utf-8") as f:
            return json.load(f), k
    t0 = time.time()
    val = compute()
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    if fmt == "pkl":
        with open(tmp, "wb") as f:
            pickle.dump(val, f)
    else:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(val, f, ensure_ascii=False)
    os.replace(tmp, path)  # never leave a half-written result behind
    with open(os.path.join(d, k + ".meta.json"), "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "spec": spec, "seconds": round(elapsed if elapsed is not None else time.time() - t0, 1),
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=1, default=str)
    log("  [done]  {} {} ({:.1f} min)".format(stage, k, (elapsed if elapsed is not None else time.time() - t0) / 60))
    return val, k


# ----------------------------------------------------------------------------------------- stages
def detect(mod, seg_path, imgsz, conf, iou, names):
    """Panel instance segmentation -> quad (fitted 4-gon), poly (simplified mask outline), conf."""
    import cv2
    import torch
    from ultralytics import YOLO

    from ir_palette import normalize_ir
    seg = YOLO(seg_path)
    out = {}
    for k, n in enumerate(names):
        img = imread_rgb(image_path("test", mod, n))
        palette = False
        if mod == "IR":
            g = normalize_ir(img)  # ironbow palette images -> gray via the fitted LUT
            palette = g is not img
            img = g
        r = seg.predict(np.ascontiguousarray(img[..., ::-1]), imgsz=imgsz, conf=conf, iou=iou, max_det=500,
                        retina_masks=True, verbose=False)[0]
        dets = []
        if r.masks is not None:
            for segpts, c in zip(r.masks.xy, r.boxes.conf.cpu().numpy()):
                if len(segpts) < 3:
                    continue
                q = fit_quad(segpts)
                if q is None:
                    continue
                simp = cv2.approxPolyDP(np.float32(segpts).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
                dets.append({"quad": q, "poly": simp.tolist() if len(simp) >= 3 else q, "conf": float(c)})
        out[sub_key("test", mod, n)] = {"dets": dets, "palette": palette}
        if k % 100 == 0:
            log("    det {} {}/{}".format(mod, k, len(names)))
    del seg
    torch.cuda.empty_cache()
    return out


def classify_all(mod, det, ckpts):
    """Score every detection with each checkpoint, reading and cropping each image only once
    (crops are shared by checkpoints trained with the same padding)."""
    import torch

    from ir_palette import normalize_ir
    from predict import classify, cls_input, load_cls
    models = [load_cls(c) for c in ckpts]
    out = [{} for _ in ckpts]
    for k, (key, rec) in enumerate(det.items()):
        img = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key))
        if mod == "IR":
            img = normalize_ir(img)
        crops = {}
        for i, (m, tf) in enumerate(models):
            ck = (tf.pad, bool(getattr(tf, "ir_norm", False)), bool(getattr(tf, "colorize", False)))
            if ck not in crops:
                src = cls_input(img, rec["dets"], tf, mod)
                crops[ck] = [crop_quad(src, d["quad"], pad=tf.pad, out=320) for d in rec["dets"]]
            out[i][key] = classify(m, tf, crops[ck]).astype(np.float32)
        if k % 100 == 0:
            log("    cls {} {}/{}".format(mod, k, len(det)))
    del models
    torch.cuda.empty_cache()
    return out


def classify_aligned(mod, det, ckpts, align):
    """classify_all with the palette images' contrast aligned to the gray images (ir_contrast.py).
    classify_all looks up ir_palette.normalize_ir when it runs, so that function is swapped for the
    call; configs without ir.palette_contrast keep their cache keys."""
    import ir_palette
    from ir_contrast import align_palette
    orig = ir_palette.normalize_ir
    ir_palette.normalize_ir = lambda img: align_palette(img, **align)
    try:
        return classify_all(mod, det, ckpts)
    finally:
        ir_palette.normalize_ir = orig


CLS_GPU_SHARE = 0.3  # checkpoints scored in one pass may take about this share of the GPU memory (file sizes)
CLS_MEM_FRACTION = 0.8  # cap of PyTorch's GPU memory while the classifiers run


@contextlib.contextmanager
def gpu_memory_cap(fraction=CLS_MEM_FRACTION):
    """Bound PyTorch's GPU memory to `fraction` of the card inside the block. Under Windows (WDDM) the driver pages
    allocations beyond the card to system memory instead of failing, so PyTorch never releases its cached blocks and
    a long pass keeps growing (11/27: one checkpoint group at 8.1 GB allocated held 12.8 GB after 17 images); with
    a cap it releases them and retries. Memory management only: the scores do not change."""
    import torch
    if not torch.cuda.is_available():
        yield
        return
    torch.cuda.set_per_process_memory_fraction(fraction)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()


def ckpt_groups(paths, share=CLS_GPU_SHARE):
    """Consecutive, roughly equal groups of checkpoint indices, each group's files adding up to about `share` of the
    GPU memory (one checkpoint at least). classify_all keeps every model of a call on the GPU: the 15 IR classifiers
    in one call (10.4 GB of fp32 weights) grew to 22.5 GB on a 16 GB card, Windows paged the rest to system memory
    and the stage ran 4x slower (11/27). Scores are unchanged, since each image's crops go through each model as
    in a single pass; without CUDA everything stays one group."""
    import torch
    if not paths or not torch.cuda.is_available():
        return [list(range(len(paths)))]
    sizes = np.array([os.path.getsize(p) for p in paths], np.float64)
    budget = max(sizes.max(), share * torch.cuda.get_device_properties(0).total_memory)
    n = int(np.ceil(sizes.sum() / budget))
    mid = np.cumsum(sizes) - sizes / 2  # each checkpoint goes to the group its middle falls in
    idx = np.minimum((mid / (sizes.sum() / n)).astype(int), n - 1)
    return [[int(i) for i in np.flatnonzero(idx == g)] for g in range(n) if (idx == g).any()]


def make_submission(det, scores, cfg):
    """Mean classifier score per detection -> labels (counts for IR, threshold for EO), polygons and
    reason sentences. Returns the submission dict and the thresholds the IR counts resolved to.
    <mod>.weights (optional, one per classifier) turns the mean into sum(w * score) / sum of the positive
    weights; a negative weight makes a classifier a penalty (only the IR ranking matters, IR uses counts).
    <mod>.groups (optional, lists of classifier indices) takes the maximum of the group means instead:
    [[0], [1, 2, 3]] flags a panel when classifier 0 or the mean of 1-3 reaches the threshold (a union)."""
    from predict import build_submission
    raw = {}
    for mod in ("EO", "IR"):
        w, groups = cfg[mod.lower()].get("weights"), cfg[mod.lower()].get("groups")
        if w is not None:
            assert len(w) == len(scores[mod]), "{}.weights needs one weight per classifier".format(mod.lower())
            w = np.asarray(w, np.float64)[:, None] / sum(x for x in w if x > 0)
        for key, rec in det[mod].items():
            st = np.stack([s[key] for s in scores[mod]]).astype(np.float64) if rec["dets"] else None
            if not rec["dets"]:
                p = []
            elif groups:
                p = np.max([st[g].mean(0) for g in groups], 0)
            else:
                p = (st * w).sum(0) if w is not None else np.mean(st, 0)
            raw[key] = {"dets": [dict(d, p_anom=float(pp)) for d, pp in zip(rec["dets"], p)],
                        "palette": rec["palette"]}
    c = {"conf_EO": cfg["eo"]["conf"], "conf_IR": cfg["ir"]["conf"], "cls_EO": cfg["eo"]["threshold"],
         "shape_EO": cfg["shape"], "shape_IR": cfg["shape"], "reason_mode": "all"}
    for flag, name, field in ((True, "count_palette", "cls_IR_palette"), (False, "count_gray", "cls_IR")):
        p = np.sort([d["p_anom"] for k, v in raw.items() if "/IR/" in k and bool(v["palette"]) == flag
                     for d in v["dets"] if d["conf"] >= c["conf_IR"]])[::-1]
        c[field] = float(p[min(cfg["ir"][name], len(p)) - 1])
    reasons = {"crack": cfg["reasons"]["crack"], "hotspot_all": cfg["reasons"]["hotspot"]}
    return build_submission(raw, c, reasons), {k: c[k] for k in ("cls_IR_palette", "cls_IR")}


def snap_stage(sub, scfg):
    from snap import snap_submission
    sub = copy.deepcopy(sub)
    snap_submission(sub, {m: scfg[m] for m in ("EO", "IR")}, scfg["min_keep"], workers=scfg.get("workers", 1),
                    verbose=False)
    return sub


def render_stage(sub, rcfg, palette, mod):
    """ir_render.refine_submission on the images of one modality, cached; returns (submission, key)."""
    from ir_render import refine_submission
    tag = "/{}/".format(mod)
    part = {k: v for k, v in sub.items() if tag in k}
    pal = {k: bool(palette.get(k)) for k in part} if mod == "IR" else {}
    sha = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]  # noqa: E731
    spec = {"mod": mod, "input": sha(part), "palette": sha(pal), "cfg": {k: v for k, v in rcfg.items() if k != "workers"},
            "code": code_fp(render_stage, ["ir_render.py", "common.py"]), "env": versions("PIL", "numpy", "shapely", "cv2")}
    out, key = cached(mod.lower() + "_render", spec, lambda: refine_submission(part, rcfg, pal, mod), fmt="json")
    return {k: out.get(k, v) for k, v in sub.items()}, key


def translate(sub, shifts):
    """Final move of every polygon by shifts[mod] = [dx, dy] px (after the VLM step, so its crops are
    unchanged). On val the snapped IR panels sit about 0.2 px up-left of the GT with YOLO11s and YOLO11m
    alike (analysis/2026-10-24/shift_scan.py)."""
    out = {}
    for key, objs in sub.items():
        dx, dy = shifts.get("EO" if "/EO/" in key else "IR", (0.0, 0.0))
        out[key] = [dict(o, points=[[round(x + dx, 2), round(y + dy, 2)] for x, y in o["points"]]) for o in objs]
    return out


def shrink_shared(sub, amounts, palette=None):
    """Pull back the edges a panel shares with touching panels by amounts[mod] px (outer edges kept):
    each panel loses the band within that distance of its neighbours. On val, after the shift, shared
    edges of small IR panels sit 0.13 px outside the GT (analysis/2026-10-25/shared_shrink_scan.py).
    amounts["IR_palette"] (optional) replaces amounts["IR"] for the palette IR images: the train flights
    leave 0 to 1.5 px between touching GT panels, gaps under 1 px are invisible in the black mask, and the
    palette images show none (analysis/2026-11-05/facing_gaps.py)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = {}
    for key, objs in sub.items():
        mod = "EO" if "/EO/" in key else "IR"
        if mod == "IR" and "IR_palette" in amounts and (palette or {}).get(key):
            mod = "IR_palette"
        d = amounts.get(mod, 0.0)
        if d <= 0 or len(objs) < 2:
            out[key] = objs
            continue
        polys = [Polygon(o["points"]).buffer(0) for o in objs]
        new = []
        for i, (o, p) in enumerate(zip(objs, polys)):
            near = [q.buffer(d, join_style=2) for j, q in enumerate(polys) if j != i and p.distance(q) < d + 0.6]
            p2 = p.difference(unary_union(near)) if near else p
            if p2.geom_type == "MultiPolygon":
                p2 = max(p2.geoms, key=lambda g: g.area)
            if near and p2.geom_type == "Polygon" and not p2.is_empty and p2.area >= 0.5 * p.area:
                # the difference brings in the neighbours' vertices: drop near-collinear points, then cap at 100
                pts = cap_vertices(list(p2.simplify(0.05, preserve_topology=True).exterior.coords[:-1]))
                o = dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in pts])
            new.append(o)
        out[key] = new
    return out


def vlm_scores(model, items, gpu_gib):
    import transformers

    from vlm_filter import fast_patch_conv3d, score_model
    if int(transformers.__version__.split(".")[0]) < 5:
        raise RuntimeError("the VLM stage needs transformers >= 5 (Qwen3.5, Gemma 4); "
                           "found {} -> pip install -r requirements.txt".format(transformers.__version__))
    fast_patch_conv3d()
    return score_model(model, items, gpu_gib)


# ------------------------------------------------------------------------------------------- run
def run(cfg):
    """Run every stage of an inference config. Returns (submission, manifest)."""
    import torch

    import predict
    import train_cls
    from ir_palette import LUT_PATH
    from predict import AMP
    # classifier scores depend on model construction, transforms and scoring only, not on the training loop
    cls_code = code_fp(classify_all, ["common.py", "ir_palette.py", "ir_norm.py"],
                       [predict.load_cls, predict.classify, predict.cls_input, train_cls.build_tf, train_cls.Rot90,
                        train_cls.make_model, train_cls.make_unip, train_cls.MILViT, train_cls.colorize]) + \
        repr((train_cls.MEAN, train_cls.STD, train_cls.MIL_R))
    from vlm_filter import PROMPT, apply, gray_hotspots, select, vlm_dtype
    t0 = time.time()
    names = test_names()
    images_fp = hashlib.sha256("|".join(names).encode()).hexdigest()[:16]
    det, scores, keys = {}, {}, {}

    def scored(specs, compute):
        """[(scores, key)] per classifier spec; the missing ones are computed in one pass."""
        missing = [i for i, s in enumerate(specs) if not os.path.exists(os.path.join(CACHE, "cls", _key("cls", s) + ".pkl"))]
        t1 = time.time()
        fresh = dict(zip(missing, compute(missing))) if missing else {}
        per_model = (time.time() - t1) / max(len(missing), 1)  # one shared pass: split its time evenly
        return [cached("cls", s, lambda i=i: fresh[i], elapsed=per_model) for i, s in enumerate(specs)]

    for mod in ("EO", "IR"):
        m = cfg[mod.lower()]
        seg = rpath(m["seg"])
        spec = {"mod": mod, "seg": file_sha(seg), "imgsz": m["imgsz"], "conf": cfg["detect"]["conf"],
                "iou": cfg["detect"]["nms_iou"], "images": images_fp,
                "lut": file_sha(LUT_PATH) if mod == "IR" else None,
                "code": code_fp(detect, ["common.py", "ir_palette.py"]),
                "env": versions("torch", "ultralytics", "cv2")}
        log("[{:5.1f} min] det {}".format((time.time() - t0) / 60, mod))
        det[mod], keys["det_" + mod] = cached("det", spec, lambda: detect(mod, seg, m["imgsz"], cfg["detect"]["conf"],
                                                                          cfg["detect"]["nms_iou"], names))
        # classifier scores: one cache entry per checkpoint; the missing ones of each checkpoint group are computed
        # in one pass and cached before the next group starts (ckpt_groups keeps the GPU memory bounded)
        ckpts = [rpath(c) for c in m["classifiers"]]
        specs = [{"det": keys["det_" + mod], "ckpt": file_sha(c), "amp": str(AMP),
                  "code": cls_code,
                  "env": versions("torch", "timm", "torchvision", "PIL")} for c in ckpts]
        groups = ckpt_groups(ckpts)
        log("[{:5.1f} min] cls {} ({} checkpoints{})".format((time.time() - t0) / 60, mod, len(ckpts),
                                                            ", groups of %s" % [len(g) for g in groups] if len(groups) > 1 else ""))
        res = []
        with gpu_memory_cap():
            for g in groups:
                res += scored([specs[i] for i in g], lambda miss, g=g: classify_all(mod, det[mod], [ckpts[g[i]] for i in miss]))
        scores[mod], keys["cls_" + mod] = [v for v, _ in res], [k for _, k in res]
        align = m.get("palette_contrast")
        if mod == "IR" and align:  # palette images re-scored with aligned contrast; gray images keep theirs
            kw = {k: v for k, v in align.items() if k != "blend"}  # align_palette() arguments
            pal = {k: v for k, v in det[mod].items() if v["palette"]}
            aspecs = [dict(s, palette_contrast=dict(kw, code=code_fp(classify_aligned, ["ir_contrast.py"])))
                      for s in specs]
            log("[{:5.1f} min] cls {} palette images, contrast aligned".format((time.time() - t0) / 60, mod))
            res = []
            with gpu_memory_cap():
                for g in groups:
                    res += scored([aspecs[i] for i in g], lambda miss, g=g: classify_aligned(mod, pal, [ckpts[g[i]] for i in miss], kw))
            if align.get("blend"):  # palette images: mean of the plain and the aligned scores
                scores[mod] = [{**s, **{k: (s[k] + v[k]) / 2 for k in v}} for s, (v, _) in zip(scores[mod], res)]
            else:
                scores[mod] = [{**s, **v} for s, (v, _) in zip(scores[mod], res)]
            keys["cls_IR_aligned"] = [k for _, k in res]
    log("[{:5.1f} min] make".format((time.time() - t0) / 60))
    spec = {"det": [keys["det_EO"], keys["det_IR"]], "cls": [keys["cls_EO"], keys["cls_IR"]],
            "eo": cfg["eo"], "ir": {k: cfg["ir"][k] for k in ("conf", "count_palette", "count_gray", "weights") if k in cfg["ir"]},
            "shape": cfg["shape"], "reasons": {k: cfg["reasons"][k] for k in ("crack", "hotspot")},  # hotspot_gray is set last
            "code": code_fp(make_submission, ["predict.py", "common.py"])}
    if "cls_IR_aligned" in keys:
        spec["cls_aligned"] = keys["cls_IR_aligned"]
        if cfg["ir"]["palette_contrast"].get("blend"):
            spec["palette_blend"] = True
    made, keys["make"] = cached("make", spec, lambda: list(make_submission(det, scores, cfg)), fmt="json")
    sub, thresholds = made
    jcfg, picks = cfg["ir"].get("jb_extra"), []
    if jcfg:  # experiment: palette panels with an unusually hot junction-box dot become hotspots (ir_jb.py)
        from ir_jb import jb_features, relabel, select_extra
        log("[{:5.1f} min] jb".format((time.time() - t0) / 60))
        spec = {"det": keys["det_IR"], "lut": file_sha(LUT_PATH),
                "code": code_fp(jb_features, ["ir_jb.py", "ir_palette.py", "common.py"]), "env": versions("cv2", "numpy")}
        feats, keys["jb"] = cached("jb", spec, lambda: jb_features(det["IR"]))
        picks = select_extra(sub, det["IR"], feats, cfg["ir"]["conf"], **jcfg)
        sub = relabel(sub, picks, cfg["reasons"]["hotspot"])
    log("[{:5.1f} min] snap".format((time.time() - t0) / 60))
    spec = {"make": keys["make"], "snap": {k: v for k, v in cfg["snap"].items() if k != "workers"},
            "code": code_fp(snap_stage, ["snap.py", "common.py"]), "env": versions("cv2", "scipy", "shapely", "numpy")}
    if jcfg:  # the relabelled panels change the snap input; configs without jb_extra keep their keys
        spec["jb_extra"] = hashlib.sha256(json.dumps([jcfg, picks]).encode()).hexdigest()[:16]
    sub, keys["snap"] = cached("snap", spec, lambda: snap_stage(sub, cfg["snap"]), fmt="json")
    log("[{:5.1f} min] vlm".format((time.time() - t0) / 60))
    palette = {k: v["palette"] for k, v in det["IR"].items()}
    items = gray_hotspots(sub, palette)
    items_fp = hashlib.sha256(json.dumps([[k, j, p] for k, j, p in items]).encode()).hexdigest()[:16]
    vcfg = cfg["vlm"]
    vlm_lists, keys["vlm"] = [], []
    for model in vcfg["models"]:
        mp = rpath(model) if os.path.isdir(rpath(model)) else model
        spec = {"items": items_fp, "model": model_dir_fp(mp), "prompt": hashlib.sha256(PROMPT.encode()).hexdigest()[:16],
                "dtype": str(vlm_dtype()), "code": code_fp(vlm_scores, ["vlm_filter.py", "common.py"]),
                "env": versions("torch", "transformers")}
        val, k = cached("vlm", spec, lambda mp=mp: vlm_scores(mp, items, vcfg.get("gpu_gib", 13)), fmt="json")
        gc.collect()  # free the previous VLM before the next one loads
        torch.cuda.empty_cache()
        vlm_lists.append(val)
        keys["vlm"].append(k)
    top = select(vlm_lists, vcfg["keep"])
    final = apply(sub, items, top)
    # inverse rendering of the panel quads (ir_render.py); ir_render includes its own IR shift, so do not
    # combine it with translate.IR. Cached on the polygons it starts from, its settings and its code.
    for mod, name in (("IR", "ir_render"), ("EO", "eo_render")):
        if cfg.get(name):
            log("[{:5.1f} min] {}".format((time.time() - t0) / 60, name))
            final, keys[name] = render_stage(final, cfg[name], palette, mod)
    if cfg.get("shared_shrink"):
        final = shrink_shared(final, cfg["shared_shrink"], palette)
    if cfg.get("translate"):
        final = translate(final, cfg["translate"])
    gray_reason = cfg["reasons"].get("hotspot_gray")
    if gray_reason:  # own sentence for the gray-IR hotspots; set after every cached stage, so no key changes
        final = {k: [dict(o, reason=gray_reason) if o["label"] == "hotspot" and "/IR/" in k and not palette[k] else o
                     for o in v] for k, v in final.items()}
    torch.cuda.empty_cache()
    def count(lab, pal=None):
        return sum(o["label"] == lab for k, v in final.items() for o in v
                   if pal is None or ("/IR/" in k and palette[k] == pal))

    manifest = {
        "config": cfg, "stage_keys": keys, "ir_thresholds": thresholds,
        "counts": {"crack": count("crack"), "hotspot_palette": count("hotspot", True),
                   "hotspot_gray": count("hotspot", False), "objects": sum(len(v) for v in final.values())},
        "gray_hotspots_vlm": {"candidates": len(items), "kept": len(top)},
        "env": versions("torch", "torchvision", "ultralytics", "timm", "transformers", "numpy", "cv2"),
        "python": sys.version.split()[0], "minutes": round((time.time() - t0) / 60, 1),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if jcfg:
        manifest["jb_extra"] = {"picked": len(picks)}
    return final, manifest
