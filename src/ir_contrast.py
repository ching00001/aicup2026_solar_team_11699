# -*- coding: utf-8 -*-
"""Contrast alignment of the palette IR images (文獻回顧.md §3 #1b, experiment).

After undoing the palette, the panels of a palette image span 2-3x the intensity spread of the gray
images (median IQR of the panel pixels: palette 107, train gray 41, test gray 36). Two steps, both
monotonic within an image:
  1. use each pixel's arc-length position along the fitted palette curve instead of its node index:
     the nodes follow the colour density and stretch the bright half (IQR 107 -> 83);
  2. rescale the panel pixels linearly so their median and IQR match the gray images.
Gray images are returned unchanged.

Result (10/23, configs/exp/qx_pc.yaml): Public hotspot 0.680 -> 0.587; the classifiers (pseudo-labelled
on the plain palette inversion) rely on its high contrast. Kept for the record, not used.
"""
import numpy as np

from ir_palette import is_palette, load_lut, to_gray

_ARC = None


def arc_positions():
    """Arc-length position (0-255) of every LUT node along the palette curve."""
    global _ARC
    if _ARC is None:
        lut = load_lut().astype(np.float64)
        seg = np.sqrt((np.diff(lut, axis=0) ** 2).sum(1))
        seg[0] = 0  # node 0 is the black anchor of the background, not part of the palette
        arc = np.concatenate([[0], np.cumsum(seg)])
        _ARC = arc / arc[-1] * 255
    return _ARC


def align_palette(img_rgb, median=160.0, iqr=40.0, arc=True):
    """Palette image -> 3-channel gray whose panel pixels have the given median and IQR."""
    if not is_palette(img_rgb):
        return img_rgb
    idx = to_gray(img_rgb)[..., 0]
    v = arc_positions()[idx] if arc else idx.astype(np.float64)
    panel = img_rgb.max(2) > 8  # the background is black
    if panel.sum() < 100:
        return np.repeat(idx[..., None], 3, axis=2)
    q25, q50, q75 = np.percentile(v[panel], [25, 50, 75])
    g = median + (v - q50) * (iqr / max(q75 - q25, 1.0))
    g = np.where(panel, np.clip(np.rint(g), 1, 255), 0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)
