# -*- coding: utf-8 -*-
"""Shared paths, label IO and polygon helpers."""
import json
import os

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "9_16_train_set", "train")
TEST_DIR = os.path.join(ROOT, "9_30_test_set", "test")
WORK = os.path.join(ROOT, "work")
MODS = ("EO", "IR")
ANOMALY = {"EO": "crack", "IR": "hotspot"}


def train_names():
    return sorted(f[:-4] for f in os.listdir(os.path.join(TRAIN_DIR, "EO", "image")) if f.endswith(".jpg"))


def test_names():
    return sorted(f[:-4] for f in os.listdir(os.path.join(TEST_DIR, "EO", "image")) if f.endswith(".jpg"))


def image_path(split, mod, name):
    base = TRAIN_DIR if split == "train" else TEST_DIR
    return os.path.join(base, mod, "image", name + ".jpg")


def sub_key(split, mod, name):
    """Submission key, e.g. test/EO/image/test_001.jpg"""
    return "{}/{}/image/{}.jpg".format(split, mod, name)


def load_shapes(mod, name):
    with open(os.path.join(TRAIN_DIR, mod, "label", name + ".json"), encoding="utf-8") as f:
        d = json.load(f)
    return [{"label": s["label"], "points": s["points"], "reason": s.get("reason")} for s in d["shapes"]]


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def fit_quad(points):
    """Fit a 4-point polygon to a mask outline (GT polygons are almost all quads)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 3:
        return None
    hull = cv2.convexHull(pts)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.005, 0.15, 30):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(-1, 2).tolist()
        if len(approx) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(hull)).tolist()


def cap_vertices(points, max_n=100):
    """Simplify a polygon until it has at most max_n vertices (submission limit)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    eps = 1.0
    while len(pts) > max_n:
        pts = cv2.approxPolyDP(pts, eps, True)
        eps *= 1.5
    return pts.reshape(-1, 2).tolist()


def crop_quad(img, points, pad=0.08, out=256):
    """Axis-aligned crop around a quad (with relative padding), resized to out x out."""
    pts = np.asarray(points, dtype=np.float32)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = x0 - pad * w, x1 + pad * w
    y0, y1 = y0 - pad * h, y1 + pad * h
    H, W = img.shape[:2]
    x0, y0 = int(max(0, np.floor(x0))), int(max(0, np.floor(y0)))
    x1, y1 = int(min(W, np.ceil(x1))), int(min(H, np.ceil(y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((out, out, 3), np.uint8)
    return cv2.resize(img[y0:y1, x0:x1], (out, out), interpolation=cv2.INTER_AREA)


def imread_rgb(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
