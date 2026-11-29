# -*- coding: utf-8 -*-
"""End-to-end inference: panel seg -> quad fit -> crop classifier -> reason.

Three sub-commands:

  raw   run the models once and cache every detection with its scores
        python predict.py raw --split val
        python predict.py raw --split test

  tune  grid-search thresholds on the cached val detections (local metric)
        python predict.py tune

  rescore  re-run only the crop classifiers on cached detections
        python predict.py rescore --split test --tag dinov2 --cls_EO work/cls_EO_dinov2.pt --cls_IR work/cls_IR_dinov2.pt

  make  apply thresholds + reasons and write a submission json
        python predict.py make --split test --out work/submission.json
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np
import torch

from common import ANOMALY, MODS, TEST_DIR, TRAIN_DIR, WORK, cap_vertices, crop_quad, fit_quad, image_path, imread_rgb, sub_key, test_names
from ir_palette import normalize_ir

DEFAULT_CFG = os.path.join(WORK, "thresholds.json")
# bf16 autocast where supported, fp16 otherwise (e.g. Colab T4)
AMP = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
       and not os.environ.get("AICUP_FP16") else torch.float16)  # AICUP_FP16=1 forces fp16 (T4 test)


def load_cls(path):
    from train_cls import build_tf, make_model
    from train_cls import MEAN, STD
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = make_model(ck["arch"], pretrained=False, size=ck["size"])
    m.load_state_dict(ck["state"])
    tf = build_tf(None, False, ck["size"], ck.get("mean", MEAN), ck.get("std", STD))
    tf.ir_norm = ck.get("ir_norm", False)
    tf.pad = ck.get("pad", 0.2)  # crop padding the classifier was trained with
    tf.colorize = ck.get("colorize", False)  # palette-native input (train_cls.colorize)
    return m.cuda().eval(), tf


def cls_input(img, dets, tf, mod):
    """Image the classifier crops from: multi-normalized IR if the checkpoint was trained that way."""
    if mod == "IR" and getattr(tf, "ir_norm", False):
        from ir_norm import ir_multinorm
        return ir_multinorm(img, [d["quad"] for d in dets if d["conf"] >= 0.3] or [d["quad"] for d in dets])
    if mod == "IR" and getattr(tf, "colorize", False):
        from train_cls import colorize
        return colorize(img)
    return img


@torch.no_grad()
def classify(model, tf, crops):
    if not crops:
        return np.zeros(0)
    x = torch.stack([tf(c) for c in crops]).cuda()
    ps = []
    for i in range(0, len(x), 128):
        b = x[i:i + 128]
        with torch.autocast("cuda", dtype=AMP):
            logits = sum(model(v).float() for v in (b, b.flip(-1), b.flip(-2), b.flip(-1, -2))) / 4
        ps.append(torch.sigmoid(logits.squeeze(1)).cpu())
    return torch.cat(ps).numpy()


def run_raw(args):
    from ultralytics import YOLO
    if args.split == "val":
        with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
            names = json.load(f)["val"]
        src = "train"
    else:
        names, src = test_names(), "test"
    raw = {}
    for mod in args.mods:
        seg = YOLO(getattr(args, "seg_" + mod))
        cls, tf = load_cls(getattr(args, "cls_" + mod))
        imgsz = getattr(args, "imgsz_" + mod)
        for k, n in enumerate(names):
            img = imread_rgb(image_path(src, mod, n))
            palette = False
            if mod == "IR":
                g = normalize_ir(img)
                palette = g is not img
                img = g
            r = seg.predict(np.ascontiguousarray(img[..., ::-1]), imgsz=imgsz, conf=0.05, iou=args.nms_iou,
                            max_det=500, retina_masks=True, verbose=False)[0]
            dets = []
            if r.masks is not None:
                confs = r.boxes.conf.cpu().numpy()
                for segpts, c in zip(r.masks.xy, confs):
                    if len(segpts) < 3:
                        continue
                    q = fit_quad(segpts)
                    if q is None:
                        continue
                    simp = cv2.approxPolyDP(np.float32(segpts).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
                    dets.append({"quad": q, "poly": simp.tolist() if len(simp) >= 3 else q, "conf": float(c)})
            src_img = cls_input(img, dets, tf, mod)
            crops = [crop_quad(src_img, d["quad"], pad=tf.pad, out=320) for d in dets]
            for d, p in zip(dets, classify(cls, tf, crops)):
                d["p_anom"] = float(p)
            raw[sub_key(src, mod, n)] = {"dets": dets, "palette": palette}
            if k % 50 == 0:
                print(mod, k, len(names), len(dets), flush=True)
    out = raw_path(args.split, args.raw_tag)
    with open(out, "wb") as f:
        pickle.dump(raw, f)
    print("saved", out)


def run_rescore(args):
    """Re-run only the crop classifiers on cached detections -> raw_<split>_<tag>.pkl"""
    with open(raw_path(args.split, args.raw_tag), "rb") as f:
        raw = pickle.load(f)
    base = os.path.dirname(TEST_DIR)
    for mod in MODS:
        if not any("/{}/".format(mod) in k for k in raw):
            continue
        cls, tf = load_cls(getattr(args, "cls_" + mod))
        for key, rec in raw.items():
            if "/{}/".format(mod) not in key:
                continue
            img = imread_rgb(os.path.join(base, key) if key.startswith("test/") else
                             os.path.join(os.path.dirname(TRAIN_DIR), key))
            if mod == "IR":
                img = normalize_ir(img)
            src_img = cls_input(img, rec["dets"], tf, mod)
            crops = [crop_quad(src_img, d["quad"], pad=tf.pad, out=320) for d in rec["dets"]]
            for d, p in zip(rec["dets"], classify(cls, tf, crops)):
                d["p_anom"] = float(p)
    out = os.path.join(WORK, "raw_{}_{}.pkl".format(args.split, args.tag))
    with open(out, "wb") as f:
        pickle.dump(raw, f)
    print("saved", out)


def run_ensemble(args):
    """Average p_anom over several rescored variants: --members a b c -> raw_<split>_<tag>.pkl"""
    raws = []
    for t in args.members:
        with open(raw_path(args.split, t), "rb") as f:
            raws.append(pickle.load(f))
    out = raws[0]
    if args.rank:
        # mixed backbones have different score scales: average per-modality rank percentiles instead
        for mod in MODS:
            keys = [k for k in out if "/{}/".format(mod) in k]
            pct = []
            for r in raws:
                v = np.array([d["p_anom"] for k in keys for d in r[k]["dets"]])
                pct.append(v.argsort().argsort() / max(len(v) - 1, 1))
            avg = np.mean(pct, axis=0)
            j = 0
            for k in keys:
                for d in out[k]["dets"]:
                    d["p_anom"] = float(avg[j])
                    j += 1
    else:
        for key, rec in out.items():
            for i, d in enumerate(rec["dets"]):
                d["p_anom"] = float(np.mean([r[key]["dets"][i]["p_anom"] for r in raws]))
    with open(raw_path(args.split, args.tag), "wb") as f:
        pickle.dump(out, f)
    print("saved", raw_path(args.split, args.tag))


def raw_path(split, tag):
    return os.path.join(WORK, "raw_{}{}.pkl".format(split, "_" + tag if tag else ""))


def load_raw(args):
    """Cached detections; --eo_tag / --ir_tag pick a classifier variant per modality (default --tag)."""
    out = {}
    for mod in MODS:
        tag = getattr(args, mod.lower() + "_tag")
        tag = args.tag if tag is None else tag
        with open(raw_path(args.split, tag), "rb") as f:
            out.update({k: v for k, v in pickle.load(f).items() if "/{}/".format(mod) in k})
    return out


def pair_key(key):
    return key.replace("/IR/", "/EO/") if "/IR/" in key else key.replace("/EO/", "/IR/")


def build_submission(raw, cfg, reasons):
    sub = {}
    for key, rec in raw.items():
        mod = "EO" if "/EO/" in key else "IR"
        objs = []
        for d in rec["dets"]:
            if d["conf"] < cfg["conf_" + mod]:
                continue
            # palette-converted IR images get their own threshold (classifier is under-confident there)
            thr = cfg.get("cls_IR_palette", cfg["cls_IR"]) if rec.get("palette") else cfg["cls_" + mod]
            anomalous = d["p_anom"] >= thr
            label = ANOMALY[mod] if anomalous else "solar_panel"
            pts = cap_vertices(d[cfg.get("shape_" + mod, cfg.get("shape", "quad"))])
            o = {"label": label, "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts]}
            if anomalous:
                o["reason"] = reasons["crack"] if mod == "EO" else None
            objs.append(o)
        sub[key] = objs
    # hotspot reason depends on whether the paired EO image has a crack
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        eo_crack = any(o["label"] == "crack" for o in sub.get(pair_key(key), []))
        for o in objs:
            if o["label"] == "hotspot":
                if cfg.get("reason_mode", "pair") == "pair":
                    o["reason"] = reasons["hotspot_board"] if eo_crack else reasons["hotspot_latent"]
                else:
                    o["reason"] = reasons["hotspot_all"]
    return sub


def run_tune(args):
    from evaluate import evaluate, gt_for
    with open(os.path.join(WORK, "splits.json"), encoding="utf-8") as f:
        names = json.load(f)["val"]
    gt = gt_for(names)
    args.split = "val"
    raw = load_raw(args)
    with open(args.reasons, encoding="utf-8") as f:
        reasons = json.load(f)
    cfg = {"conf_EO": 0.3, "conf_IR": 0.3, "cls_EO": 0.5, "cls_IR": 0.5, "shape": "quad", "reason_mode": "pair"}

    def loc(c):
        return evaluate(build_submission(raw, c, reasons), gt, text=False, verbose=False)

    # coordinate descent over the 4 thresholds, then shape choice
    grids = {"conf_EO": np.arange(0.1, 0.81, 0.05), "conf_IR": np.arange(0.1, 0.81, 0.05),
             "cls_EO": np.arange(0.05, 0.96, 0.05), "cls_IR": np.arange(0.05, 0.96, 0.05)}
    best = loc(cfg)["S_loc"]
    for _ in range(2):
        for k, grid in grids.items():
            for v in grid:
                c = dict(cfg, **{k: round(float(v), 2)})
                s = loc(c)["S_loc"]
                if s > best + 1e-6:
                    best, cfg = s, c
        print("pass done: S_loc {:.4f} {}".format(best, cfg))
    for shape in ("quad", "poly"):
        print("shape", shape, "S_loc {:.4f}".format(loc(dict(cfg, shape=shape))["S_loc"]))
    for mode in ("pair", "all"):
        print("reason_mode", mode)
        evaluate(build_submission(raw, dict(cfg, reason_mode=mode), reasons), gt)
    with open(args.cfg, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print("saved", args.cfg)


def run_make(args):
    raw = load_raw(args)
    with open(args.cfg, encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.reasons, encoding="utf-8") as f:
        reasons = json.load(f)
    # count-matched IR thresholds: pick the k highest-scoring panels per image type, so
    # different classifiers can be compared on the leaderboard at the same number of hotspots
    for key, flag in (("count_IR_palette", True), ("count_IR", False)):
        if key in cfg:
            p = np.sort([d["p_anom"] for k, v in raw.items() if "/IR/" in k and bool(v.get("palette")) == flag
                         for d in v["dets"] if d["conf"] >= cfg["conf_IR"]])[::-1]
            thr = float(p[min(cfg[key], len(p)) - 1])
            cfg["cls_IR_palette" if flag else "cls_IR"] = thr
            print("{} = {} -> threshold {:.5f}".format(key, cfg[key], thr))
    sub = build_submission(raw, cfg, reasons)
    # leaderboard diagnostics: blank reasons isolate 0.7*S_loc; dropping a label isolates its F1
    for objs in sub.values():
        if args.blank_reasons:
            for o in objs:
                if "reason" in o:
                    o["reason"] = ""
        objs[:] = [o for o in objs if o["label"] not in args.drop_labels]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    n = sum(len(v) for v in sub.values())
    na = sum(o["label"] != "solar_panel" for v in sub.values() for o in v)
    print("wrote {} ({} images, {} objects, {} anomalies)".format(args.out, len(sub), n, na))
    if args.split == "test":
        # test_images.csv for make_submission.py --check (official file was not in the download)
        csv_path = os.path.join(WORK, "test_images.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.write("filename\n")
            for n_ in test_names():
                for mod in MODS:
                    f.write(sub_key("test", mod, n_) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["raw", "rescore", "ensemble", "tune", "make"])
    ap.add_argument("--members", nargs="*", default=[], help="ensemble: tags to average")
    ap.add_argument("--rank", action="store_true", help="ensemble: average rank percentiles (mixed backbones)")
    ap.add_argument("--tag", default="", help="classifier variant: rescore writes / tune+make read raw_<split>_<tag>.pkl")
    ap.add_argument("--mods", nargs="+", default=list(MODS), help="raw: modalities to run")
    ap.add_argument("--raw_tag", default="", help="raw writes / rescore reads raw_<split>_<raw_tag>.pkl (default: base cache)")
    ap.add_argument("--eo_tag", default=None, help="override --tag for EO detections")
    ap.add_argument("--ir_tag", default=None, help="override --tag for IR detections")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--seg_EO", default=os.path.join(WORK, "runs", "seg_EO", "weights", "best.pt"))
    ap.add_argument("--seg_IR", default=os.path.join(WORK, "runs", "seg_IR", "weights", "best.pt"))
    ap.add_argument("--cls_EO", default=os.path.join(WORK, "cls_EO.pt"))
    ap.add_argument("--cls_IR", default=os.path.join(WORK, "cls_IR.pt"))
    ap.add_argument("--imgsz_EO", type=int, default=1280)
    ap.add_argument("--imgsz_IR", type=int, default=960)
    ap.add_argument("--nms_iou", type=float, default=0.5)
    ap.add_argument("--reasons", default=os.path.join(WORK, "reasons.json"))
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--out", default=os.path.join(WORK, "submission.json"))
    ap.add_argument("--blank_reasons", action="store_true", help="diagnostic: empty every reason")
    ap.add_argument("--drop_labels", nargs="*", default=[], help="diagnostic: remove objects with these labels")
    args = ap.parse_args()
    {"raw": run_raw, "rescore": run_rescore, "ensemble": run_ensemble, "tune": run_tune, "make": run_make}[args.cmd](args)


if __name__ == "__main__":
    main()
