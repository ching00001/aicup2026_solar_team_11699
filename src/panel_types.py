# -*- coding: utf-8 -*-
"""Visual types of the IR panels (解決方案.md 11/15, 11/19), used by postprocess.add_types.

Features: the generic DINOv2-B reg4 (timm vit_base_patch14_reg4_dinov2.lvd142m, no fine-tuning) on the crop of every
IR detection of the run with conf >= 0.3 (palette images mapped back to gray by normalize_ir, crop_quad pad 0.2,
320 px, one JPEG q95 round trip, resized to 252 px); CLS token and mean patch token, averaged over the crop and its
180-degree rotation, float16 (= analysis/2026-11-02/prep_ssl_crops.py + analysis/2026-11-10/extract_feats.py, the
features the type classes were found on). Types: PCA 32 (whitened) and k-means 8, fitted on the palette panels the
submission predicts as hotspots (p >= the 1,122nd highest p; analysis/2026-11-15/midband_types.py) and frozen in
work/types_k8.npz, each panel goes to its nearest centre; the 8 classes form the groups named by looking at their
montages (11/15): dark (1, 7), marker (6), bright (3, 4, 0), overlay (5, 2).

    python src/panel_types.py fit        # (re)writes work/types_k8.npz from the current model run (run_train step)
"""
import argparse
import io
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import TEST_DIR, WORK, crop_quad, imread_rgb

ARCH = "vit_base_patch14_reg4_dinov2.lvd142m"
SIZE = 252
PARAMS = os.path.join(WORK, "types_k8.npz")
GROUPS = {"dark": (1, 7), "marker": (6,), "bright": (3, 4, 0), "overlay": (5, 2)}
N_PRED = 1122          # palette panels the type space is fitted on (top p, 11/15)
BATCH = 256


def _crop_bytes(rows):
    """JPEG q95 bytes of every row's crop, in row order (rows of one image are read from one decode)."""
    from ir_palette import normalize_ir
    out, cur, img = [], None, None
    for r in rows:
        if r["key"] != cur:
            cur = r["key"]
            img = normalize_ir(imread_rgb(os.path.join(os.path.dirname(TEST_DIR), cur)))
        c = crop_quad(img, r["quad"], pad=0.2, out=320)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok
        out.append(buf.tobytes())
    return out


def features(rows, log=print):
    """float16 (len(rows), 1536) generic DINOv2 features of the rows' crops."""
    import torch
    from PIL import Image

    from predict import AMP
    from train_cls import build_tf, make_model, norm_stats
    model = make_model(ARCH, pretrained=True, size=SIZE).cuda().eval()
    tf = build_tf(None, False, SIZE, *norm_stats(model))
    blobs = _crop_bytes(rows)
    out = []
    with torch.no_grad(), ThreadPoolExecutor(8) as ex:
        for b in range(0, len(blobs), BATCH):
            x = torch.stack(list(ex.map(lambda s: tf(Image.open(io.BytesIO(s)).convert("RGB")), blobs[b:b + BATCH]))).cuda()
            with torch.autocast("cuda", dtype=AMP):
                f = 0
                for v in (x, x.flip(-1, -2)):
                    t = model.forward_features(v).float()
                    f = f + torch.cat([t[:, 0], t[:, model.num_prefix_tokens:].mean(1)], 1)
            out.append((f / 2).cpu().numpy().astype(np.float16))
            if (b // BATCH) % 40 == 0:
                log("    types: features %d / %d" % (b, len(blobs)))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out)


def assign(F, params=PARAMS):
    """Nearest frozen k-means centre in the whitened PCA space -> class 0-7."""
    z = np.load(params)
    X = (F.astype(np.float32) - z["mean"]) @ z["components"].T / np.sqrt(z["explained_variance"])
    d = ((X[:, None, :] - z["centers"][None]) ** 2).sum(-1)
    return d.argmin(1)


def group_names(classes):
    g = np.full(len(classes), "other", object)
    for name, ids in GROUPS.items():
        g[np.isin(classes, ids)] = name
    return g


def fit(F_pal, p_pal, out=PARAMS):
    """PCA 32 (whitened) + k-means 8 on the predicted palette panels, as analysis/2026-11-15/midband_types.py."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    cut = np.sort(p_pal)[::-1][N_PRED - 1]
    F = F_pal.astype(np.float32)
    pred = np.where(p_pal >= cut)[0]
    pca = PCA(32, whiten=True, random_state=0).fit(F[pred])
    km = KMeans(8, n_init=10, random_state=0).fit(pca.transform(F[pred]))
    np.savez(out, mean=pca.mean_.astype(np.float32), components=pca.components_.astype(np.float32),
             explained_variance=pca.explained_variance_.astype(np.float32), centers=km.cluster_centers_.astype(np.float32))
    return km.predict(pca.transform(F))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "exp", "qllxh_dio.yaml"))
    a = ap.parse_args()
    import postprocess as pp
    from pipeline import load_config, run
    _, manifest = run(load_config(a.config, []))
    rows = pp.load_rows(manifest)
    F = features(rows)
    pal = np.array([r["pal"] for r in rows])
    lab = fit(F[pal], np.array([r["p"] for r in rows])[pal])
    print("wrote", PARAMS, "| palette panels per class:", np.bincount(lab, minlength=8).tolist())


if __name__ == "__main__":
    main()
