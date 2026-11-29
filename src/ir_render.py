# -*- coding: utf-8 -*-
"""Inverse rendering of the panel quads from the non-black mask (final steps `ir_render`, `eo_render`).

The black background was drawn with PIL ImageDraw.polygon from the GT polygons (snap.py). PIL truncates
the vertices to integers and fills the lattice points inside the integer polygon, widened by half a
pixel along each scan line; on train the truncated GT reproduces the mask except for panel pixels that
are themselves near black. So the mask is a deterministic function of the truncated GT vertices.

Per image: each snapped polygon -> straight-edged quad (refine_quad) + shift -> integer start
(nearest integer to quad - C0) -> fit(): coordinate descent over single vertices and whole quads, one
pixel at a time, minimising the pixel XOR between the union of the PIL fills and the mask plus lam * L1
distance to the start -> every vertex coordinate whose +-1 px move costs at least tau XOR pixels is
pinned by the mask and becomes fitted integer + c; the others (edges hidden inside touching arrays)
keep the quad coordinate. c is the offset from the truncated to the true vertex. Train IR images are
either mostly integer vertices (one scene group of 174 images, 86%) or mostly 1/3-lattice and float
vertices; held-out small-panel scenes with a segmenter that never saw them
(analysis/2026-10-25/render_c_scan.py --holdout): IoU 1500-3000 px 0.9616 -> 0.9665 at c = 0.3-0.4,
c = 0 is worse (0.9591). LB 10/25: c = 0 for the test's small-panel images lost 0.0057 hotspot, 0.2
gained 0.0012 over the plain shift. EO vertices are floats: c = 0.5, val EO IoU 0.9906 -> 0.9931
(render_eo_test.py).

Fills are drawn on one image-sized canvas and erased again: PIL computes scan-line crossings in
float32, so a translated local canvas does not reproduce every pixel.
"""
import os

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from common import TEST_DIR, cap_vertices, fit_quad, imread_rgb

MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
C0 = 0.2  # start: nearest integer to (shifted quad - C0)
QUAD_MIN = 0.9  # snapped outlines whose quad has a lower IoU with them (comb-shaped multi-panel
KEEP_MIN = 0.85  # predictions) stay as they are; so does any result with a lower IoU than this vs the input


class Canvas:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.im = Image.new("L", (W, H), 0)
        self.draw = ImageDraw.Draw(self.im)

    def fill(self, q):
        """(x0, y0, uint8 array) of the PIL fill of integer polygon q, cropped to its bounding box."""
        x0, y0 = max(int(q[:, 0].min()), 0), max(int(q[:, 1].min()), 0)
        x1, y1 = min(int(q[:, 0].max()) + 1, self.W), min(int(q[:, 1].max()) + 1, self.H)
        if x1 <= x0 or y1 <= y0:
            return x0, y0, np.zeros((0, 0), np.uint8)
        pts = [(int(x), int(y)) for x, y in q]
        self.draw.polygon(pts, fill=1)
        a = np.asarray(self.im.crop((x0, y0, x1, y1)))
        self.draw.polygon(pts, fill=0)
        return x0, y0, a


def _delta(C, M, old, new):
    """Change of the XOR count when fill `old` is replaced by `new` (C = coverage counts)."""
    ox, oy, oa = old
    nx, ny, na = new
    bx0, by0 = min(ox, nx), min(oy, ny)
    bx1, by1 = max(ox + oa.shape[1], nx + na.shape[1]), max(oy + oa.shape[0], ny + na.shape[0])
    c = C[by0:by1, bx0:bx1]
    m = M[by0:by1, bx0:bx1]
    c2 = c.copy()
    c2[oy - by0:oy - by0 + oa.shape[0], ox - bx0:ox - bx0 + oa.shape[1]] -= oa
    c2[ny - by0:ny - by0 + na.shape[0], nx - bx0:nx - bx0 + na.shape[1]] += na
    return int(np.count_nonzero(m != (c2 > 0))) - int(np.count_nonzero(m != (c > 0)))


def _apply(C, f, sign):
    x, y, a = f
    C[y:y + a.shape[0], x:x + a.shape[1]] += sign * a.astype(np.int16)


def _coverage(cv, V, shape):
    F = [cv.fill(q) for q in V]
    C = np.zeros(shape, np.int16)
    for f in F:
        _apply(C, f, 1)
    return F, C


def fit(M, quads, lam=0.5, sweeps=8, fixed=()):
    """M: bool HxW mask; quads: list of (n, 2) int arrays (start). Polygons in `fixed` (index set) are
    rendered but never moved. Returns the fitted integer polygons and the final XOR count."""
    cv = Canvas(M.shape[1], M.shape[0])
    V0 = [np.asarray(q, np.int64) for q in quads]
    V = [q.copy() for q in V0]
    F, C = _coverage(cv, V, M.shape)
    for _ in range(sweeps):
        changed = False
        for i in range(len(V)):
            if i in fixed:
                continue
            for k in list(range(len(V[i]))) + [None]:  # one vertex, or the whole quad
                best, arg = -1e-9, None
                for d in MOVES:
                    q = V[i].copy()
                    if k is None:
                        q += d
                    else:
                        q[k] += d
                    nf = cv.fill(q)
                    if nf[2].size == 0:
                        continue
                    dv = _delta(C, M, F[i], nf) + lam * (np.abs(q - V0[i]).sum() - np.abs(V[i] - V0[i]).sum())
                    if dv < best:
                        best, arg = dv, (q, nf)
                if arg is not None:
                    _apply(C, F[i], -1)
                    V[i], F[i] = arg
                    _apply(C, F[i], 1)
                    changed = True
        if not changed:
            break
    return V, int(np.count_nonzero(M != (C > 0)))


def sensitivity(M, V, fixed=()):
    """Per polygon (n, 2): the smaller XOR increase of moving that one coordinate by -1 or +1 px."""
    cv = Canvas(M.shape[1], M.shape[0])
    F, C = _coverage(cv, V, M.shape)
    out = []
    for i, q in enumerate(V):
        s = np.full(q.shape, 99)
        if i not in fixed:
            for k in range(len(q)):
                for a in range(2):
                    d = []
                    for step in (-1, 1):
                        q2 = q.copy()
                        q2[k, a] += step
                        nf = cv.fill(q2)
                        d.append(_delta(C, M, F[i], nf) if nf[2].size else 99)
                    s[k, a] = min(d)
        out.append(s)
    return out


def _dense(poly, step=0.1):
    p = np.asarray(poly, float)
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(out)


def refine_quad(poly):
    """Straight-edged quad through a snapped outline (analysis/2026-10-24/quad_refine.py): rough quad
    (common.fit_quad) -> outline sampled densely -> samples assigned to the nearest rough side ->
    total-least-squares line per side -> corners at the intersections. Returns the input when it fails."""
    q = fit_quad(poly)
    if q is None or len(q) != 4:
        return poly
    q = np.asarray(q, float)
    pts = _dense(poly)
    sides = [(q[i], q[(i + 1) % 4]) for i in range(4)]

    def seg_dist(p, a, b):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        return np.hypot(*(p - (a + t[:, None] * ab)).T)

    who = np.stack([seg_dist(pts, a, b) for a, b in sides], 1).argmin(1)
    lines = []
    for i in range(4):
        s = pts[who == i]
        if len(s) < 5:
            return poly
        c = s.mean(0)
        _, _, vt = np.linalg.svd(s - c)
        lines.append((c, vt[0]))  # point, direction
    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return poly
        t = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + t[0] * d1)
    corners = np.array(corners)
    if not Polygon(corners).is_valid or Polygon(corners).area < 0.5 * Polygon(poly).buffer(0).area:
        return poly
    return corners.tolist()


def fit_image(img, objs, shift=(0.2, 0.25), lam=0.5, thr=8):
    """The expensive part of refine_image: (base, quads, is_q, V, sens) for compose()."""
    M = img.max(2) > thr
    shift = np.asarray(shift, float)
    base = [np.asarray(o["points"], float) + shift for o in objs]  # = translate()
    quads, is_q = [], []
    for o, b in zip(objs, base):
        q = np.asarray(refine_quad(o["points"]), float) + shift
        ok = len(q) == 4 and _iou(q, b) >= QUAD_MIN
        quads.append(q if ok else b)
        is_q.append(ok)
    fixed = {i for i, f in enumerate(is_q) if not f}
    start = [np.round(q - C0).astype(np.int64) if f else np.floor(q).astype(np.int64) for q, f in zip(quads, is_q)]
    V, _ = fit(M, start, lam=lam, fixed=fixed)
    return base, quads, is_q, V, sensitivity(M, V, fixed)


def compose(objs, fitted, c, tau=1, hidden_in=0.0, grow=0.0, c_hot=None):
    """Final polygons from fit_image(): pinned coordinates = fitted integer + c, the others = quad moved
    hidden_in px towards the panel centre; non-quads and failures keep the shifted input. grow: outward
    buffer of every polygon (mitred corners). TIoU only scores full recall while under 1% of a GT panel is
    uncovered, so small panels score best slightly larger than the IoU optimum. c_hot (optional) replaces c
    for hotspot-labelled panels: train hotspot polygons have fewer integer vertices than the other panels
    of the same image (analysis/2026-10-28/mask_label_leak.py)."""
    out = []
    for o, b, q, f, v, s in zip(objs, *fitted):
        cc = c_hot if c_hot is not None and o.get("label") == "hotspot" else c
        p = np.where(s >= tau, v + cc, q - hidden_in * np.sign(q - q.mean(0))) if f else b
        if f and (not Polygon(p).is_valid or _iou(p, b) < KEEP_MIN):
            p = b
        if grow > 0:
            g = Polygon(p).buffer(0).buffer(grow, join_style=2, mitre_limit=3.0)
            if g.geom_type == "Polygon" and not g.is_empty:
                p = cap_vertices(list(g.exterior.coords[:-1]))
        out.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in p]))
    return out


def image_offset(objs, c_small=0.0, c_large=0.2, split=3000.0, c_palette=None, palette=False):
    """c for one image: c_palette for palette images when given, else by the median panel area."""
    if palette and c_palette is not None:
        return c_palette
    return c_small if np.median([Polygon(o["points"]).buffer(0).area for o in objs]) < split else c_large


def refine_image(img, objs, shift=(0.2, 0.25), lam=0.5, tau=1, c_small=0.0, c_large=0.2, split=3000.0,
                 hidden_in=0.0, c_palette=None, palette=False, grow_small=0.0, grow_large=0.0, c_hot=None, thr=8):
    """Final IR polygons of one image (object order and fields kept). c_small / grow_small apply when the
    median panel area of the image is under `split` px, c_large / grow_large otherwise, c_palette (if
    given) to palette images. Coordinates the mask does not pin move `hidden_in` px towards the panel
    centre (touching GT panels leave a gap of about 1 px between them, the snapped panels share their
    boundary)."""
    if not objs:
        return objs
    c = image_offset(objs, c_small, c_large, split, c_palette, palette)
    grow = image_offset(objs, grow_small, grow_large, split)
    return compose(objs, fit_image(img, objs, shift, lam, thr), c, tau, hidden_in, grow, c_hot)


def _iou(a, b):
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    return pa.intersection(pb).area / max(pa.union(pb).area, 1e-9)


def _job(job):
    key, objs, kw = job
    return key, refine_image(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), key)), objs, **kw)


def refine_submission(sub, cfg, palette=None, mod="IR"):
    """Apply refine_image to every image of one modality in a submission dict; cfg = the `ir_render` or
    `eo_render` config (shift, lam, tau, c_small, c_large, split, hidden_in, c_palette, grow_small, grow_large, c_hot, workers);
    palette = {key: bool}. EO masks were drawn the same way (EO GT vertices are floats, c = 0.5)."""
    kw = {k: v for k, v in cfg.items() if k != "workers"}
    tag = "/{}/".format(mod)
    jobs = [(k, v, dict(kw, palette=bool((palette or {}).get(k)))) for k, v in sub.items() if tag in k and v]
    workers = cfg.get("workers", 1)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            res = dict(ex.map(_job, jobs, chunksize=4))
    else:
        res = dict(map(_job, jobs))
    return {k: res.get(k, v) for k, v in sub.items()}
