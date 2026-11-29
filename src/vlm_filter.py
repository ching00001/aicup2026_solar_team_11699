# -*- coding: utf-8 -*-
"""Zero-shot VLM filter for the gray-IR hotspots (second opinion on the DINOv2 picks).

The gray test IR scenes look like the training set, yet the DINOv2 gray picks reached a leaderboard
precision of only ~0.28. Zero-shot VLMs ranked them well: of 140 picks, the 40 they liked best were
right ~62% of the time, the other 100 ~14%. Every hotspot in a gray IR image of --sub is cropped like
the classifier crops (pad 0.2, 320 px); each model gives P(yes) for PROMPT from its first answer
token; the models' rank percentiles are averaged and only the top --keep stay hotspots, the rest
become solar_panel. (Relabel, never delete: a group of hotspots without any match zeroes F1_TEXT.)

Needs transformers >= 5 (Qwen3.5, Gemma 4); requirements.txt pins it.
Precision: bf16 where the GPU supports it, otherwise fp16 (Colab T4).

    python vlm_filter.py --sub ../work/final_snap.json --out ../work/final_submission.json --raw ../work/raw_test_final_IR_Qens.pkl
    python vlm_filter.py ... --models ../work/pretrained/vlm/Qwen3-VL-4B-Instruct ...   # subset for smaller GPUs
    python vlm_filter.py ... --reuse_bench ../analysis/2026-10-17                       # cached scores of the LB run
"""
import argparse
import copy
import gc
import json
import os
import pickle
import time

import numpy as np
import torch
from PIL import Image

from common import TEST_DIR, WORK, crop_quad, imread_rgb

PROMPT = ("This is a crop of a thermal infrared (grayscale, brighter = hotter) drone image of a solar panel array. "
          "Look at the panel in the center of the crop. Does it have a hot spot, i.e. a localized area "
          "(a cell, a group of cells or a strip) that is clearly brighter than the rest of that panel? Answer yes or no.")
VLM_DIR = os.path.join(WORK, "pretrained", "vlm")
DEFAULT_MODELS = ["Qwen3-VL-4B-Instruct", "Qwen3.5-9B", "gemma-4-E4B-it", "InternVL3_5-8B-HF"]


def fast_patch_conv3d():
    """VLM patch embeddings are Conv3d with stride == kernel applied to inputs of exactly one patch.
    On torch nightly + RTX 50 that falls back to aten::slow_conv_dilated3d (~4 s per crop). For that
    case the convolution is just a matmul, so compute it as F.linear (same result, ~0.1 s per crop)."""
    import torch.nn.functional as F
    orig = torch.nn.Conv3d.forward

    def forward(self, x):
        k = tuple(self.kernel_size)
        if (tuple(self.stride) == k and self.groups == 1 and tuple(self.padding) == (0, 0, 0)
                and x.dim() == 5 and tuple(x.shape[2:]) == k):
            w = self.weight.reshape(self.out_channels, -1)
            y = F.linear(x.reshape(x.shape[0], -1).to(w.dtype), w, self.bias)
            return y.reshape(x.shape[0], self.out_channels, 1, 1, 1)
        return orig(self, x)

    torch.nn.Conv3d.forward = forward


def gray_hotspots(sub, palette):
    """(key, object index, points) of every hotspot in a gray IR image, in file order.
    palette: {IR key: is palette image} or the path of a raw cache that holds the flags."""
    if isinstance(palette, str):
        with open(palette, "rb") as f:
            palette = {k: v["palette"] for k, v in pickle.load(f).items() if "/IR/" in k}
    return [(k, j, o["points"]) for k in sorted(sub) if "/IR/" in k and not palette[k]
            for j, o in enumerate(sub[k]) if o["label"] == "hotspot"]


def vlm_dtype():
    """bf16 where supported, fp16 otherwise (Colab T4); AICUP_FP16=1 forces fp16 for testing."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not os.environ.get("AICUP_FP16"):
        return torch.bfloat16
    return torch.float16


def select(score_lists, keep):
    """Indices of the `keep` items with the best mean rank percentile over the models."""
    if not score_lists or not len(score_lists[0]):
        return set()
    ranks = [np.asarray(s).argsort().argsort() / max(len(s) - 1, 1) for s in score_lists]
    return set(np.argsort(-np.mean(ranks, 0))[:keep])


def apply(sub, items, top):
    """Copy of sub with every item outside `top` relabelled solar_panel (never deleted)."""
    out = copy.deepcopy(sub)
    for n, (k, j, _) in enumerate(items):
        if n not in top:
            out[k][j]["label"] = "solar_panel"
            out[k][j].pop("reason", None)
    return out


def score_model(path, items, gpu_gib):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = vlm_dtype()
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=dtype, device_map="auto", max_memory={0: "{}GiB".format(gpu_gib), "cpu": "40GiB"}).eval()
    tok = proc.tokenizer
    yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")})
    no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")})
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    # answer directly (Qwen3.x templates otherwise open a <think> block before the answer)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cache, out, t0 = {}, [], time.time()
    for k, _, pts in items:
        if k not in cache:
            cache[k] = imread_rgb(os.path.join(os.path.dirname(TEST_DIR), k))
        img = Image.fromarray(crop_quad(cache[k], pts, pad=0.2, out=320))
        inp = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inp).logits[0, -1].float()
        p = torch.softmax(logits[yes + no], 0)
        out.append(float(p[:len(yes)].sum()))
    print("{}: {} crops, {:.2f} s/crop".format(os.path.basename(path.rstrip("\\/")), len(items),
                                               (time.time() - t0) / max(len(items), 1)), flush=True)
    del model
    gc.collect()  # accelerate hooks keep reference cycles: collect before freeing GPU memory
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="submission after snap.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default=os.path.join(WORK, "raw_test_segIRm_Qens.pkl"),
                    help="raw cache with the per-image palette flag")
    ap.add_argument("--models", nargs="+", default=[os.path.join(VLM_DIR, m) for m in DEFAULT_MODELS],
                    help="local model folders or HF ids")
    ap.add_argument("--keep", type=int, default=40)
    ap.add_argument("--gpu_gib", type=int, default=13, help="GPU memory cap per model; the rest is offloaded to CPU")
    ap.add_argument("--reuse_bench", default=None, help="folder with vlm_bench_<model>.json: reuse their gray_hotspot scores")
    ap.add_argument("--bench_sub", default=os.path.join(WORK, "submission_snap.json"),
                    help="submission the cached scores were computed on (its gray hotspots must match --sub)")
    ap.add_argument("--scores_out", default=None, help="save the per-model scores (json)")
    args = ap.parse_args()
    fast_patch_conv3d()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    items = gray_hotspots(sub, args.raw)
    print("gray hotspots: {} in {} images".format(len(items), len({k for k, _, _ in items})))
    if args.reuse_bench:
        with open(args.bench_sub, encoding="utf-8") as f:
            ref = gray_hotspots(json.load(f), args.raw)
        assert [(k, p) for k, _, p in ref] == [(k, p) for k, _, p in items], \
            "gray hotspots differ from {}: cached scores do not apply, run the models".format(args.bench_sub)
    scores = {}
    for m in args.models:
        name = os.path.basename(m.rstrip("\\/"))
        bench = os.path.join(args.reuse_bench, "vlm_bench_{}.json".format(name)) if args.reuse_bench else None
        if bench and os.path.exists(bench):
            with open(bench) as f:
                s = [r[2] for r in json.load(f) if r[0] == "gray_hotspot"]
            assert len(s) == len(items), "{}: {} cached scores for {} hotspots".format(name, len(s), len(items))
            print("{}: reused {}".format(name, bench))
        else:
            s = score_model(m, items, args.gpu_gib)
        scores[name] = s
    top = select(list(scores.values()), args.keep)
    out = apply(sub, items, top)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    if args.scores_out:
        with open(args.scores_out, "w", encoding="utf-8") as f:
            json.dump({"items": [[k, j] for k, j, _ in items], "scores": scores}, f)
    print("kept {} of {} gray hotspots ({} images) -> {}".format(
        len(top), len(items), len({items[n][0] for n in top}), args.out))


if __name__ == "__main__":
    main()
