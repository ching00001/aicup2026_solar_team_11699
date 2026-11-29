# -*- coding: utf-8 -*-
"""Undo the false-color (ironbow-like) palette on some test IR images.

All training IR images are grayscale, but ~29% of test IR images are rendered
with an ironbow-like palette. No standard matplotlib colormap matches it well,
so we fit the palette curve directly: a 1-D batch self-organizing map with 256
nodes, initialised on `inferno` (dark->bright), is fitted to the colour cloud of
the palette images. Each pixel is then mapped to the index of its nearest node,
which recovers a monotonic "temperature" grayscale.

    python ir_palette.py --fit     # writes work/ironbow_lut.npy
"""
import argparse
import glob
import os

import matplotlib
import numpy as np
from PIL import Image

from common import TEST_DIR, WORK

LUT_PATH = os.path.join(WORK, "ironbow_lut.npy")
_LUT = None
_LUT_SQ = None


def is_palette(img_rgb):
    a = img_rgb[::4, ::4].astype(np.int16)
    return (np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) > 5


def fit(samples, iters=40):
    nodes = matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255
    idx = np.arange(256)
    for it in range(iters):
        sigma = 24 * (1.5 / 24) ** (it / (iters - 1))
        d = ((samples[:, None, :] - nodes[None]) ** 2).sum(-1)
        bmu = d.argmin(1)
        cnt = np.bincount(bmu, minlength=256).astype(np.float64)
        sums = np.stack([np.bincount(bmu, weights=samples[:, c], minlength=256) for c in range(3)], 1)
        K = np.exp(-((idx[:, None] - idx[None]) ** 2) / (2 * sigma ** 2))
        num = K @ sums
        den = K @ cnt
        ok = den > 1e-6
        nodes[ok] = num[ok] / den[ok][:, None]
    # anchor both ends so background black stays 0
    nodes[0] = 0
    return nodes.astype(np.float32)


def load_lut():
    global _LUT, _LUT_SQ
    if _LUT is None:
        _LUT = np.load(LUT_PATH).astype(np.float32)
        _LUT_SQ = (_LUT ** 2).sum(1)
    return _LUT


def to_gray(img_rgb):
    """Map palette RGB -> 3-channel grayscale (uint8), like the training IR images."""
    lut = load_lut()
    flat = img_rgb.reshape(-1, 3).astype(np.float32)
    # nearest node via |x|^2 - 2 x.l + |l|^2, in chunks to bound memory
    out = np.empty(len(flat), np.uint8)
    for s in range(0, len(flat), 65536):
        x = flat[s:s + 65536]
        d = _LUT_SQ[None] - 2 * x @ lut.T
        out[s:s + 65536] = d.argmin(1)
    g = out.reshape(img_rgb.shape[:2])
    return np.repeat(g[..., None], 3, axis=2)


def normalize_ir(img_rgb):
    return to_gray(img_rgb) if is_palette(img_rgb) else img_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    if args.fit:
        rng = np.random.default_rng(0)
        px = []
        for f in sorted(glob.glob(os.path.join(TEST_DIR, "IR", "image", "*.jpg"))):
            a = np.asarray(Image.open(f).convert("RGB"))
            if not is_palette(a):
                continue
            a = a.reshape(-1, 3)
            a = a[a.astype(np.int32).sum(1) > 30]
            px.append(a[rng.choice(len(a), min(len(a), 3000), replace=False)])
        print("palette images: {}".format(len(px)))
        px = np.concatenate(px).astype(np.float64)
        lut = fit(px)
        d = np.sqrt(((px[:, None] - lut[None]) ** 2).sum(-1)).min(1)
        print("fit error: mean {:.1f}, p90 {:.1f}".format(d.mean(), np.percentile(d, 90)))
        lum = lut @ np.array([0.299, 0.587, 0.114])
        print("luminance monotonic fraction: {:.2f}".format((np.diff(lum) >= 0).mean()))
        os.makedirs(WORK, exist_ok=True)
        np.save(LUT_PATH, lut)
        print("saved", LUT_PATH)


if __name__ == "__main__":
    main()
