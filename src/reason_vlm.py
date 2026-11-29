# -*- coding: utf-8 -*-
"""Root-cause text generator: a LoRA-fine-tuned vision-language model writes the `reason` of every anomaly.

The organisers (11/17) require the reason, like the location, to be produced by the team's ML system from the
image; fixed sentences per predicted class are not allowed. This module fine-tunes Qwen3-VL-4B-Instruct (Apache-2.0)
with LoRA on the training anomalies: input = the anomaly crop (+ evidence images, below), target = its annotated
reason. At inference every crack / hotspot object of the submission gets its own generated sentence (greedy
decoding, deterministic).

Inputs per anomaly
  EO crack     the crack crop of the EO image (pad 0.2, 320 px).
  IR hotspot   the hotspot crop of the IR image (palette frames mapped back to grayscale with ir_palette, like the
               classifiers), plus the crop of the largest crack detected in the same frame's EO image when there
               is one. Training data: 215 of the 223 "broken board" hotspot reasons come with a crack in the EO
               frame, none of the latent-crack / bypass-diode ones do; diode vs latent is the shape of the hot area.
               Training uses the annotated EO cracks, inference the cracks of the submission (the crack detector).
  canon        (adapter option, train --canon; recorded in train_config.json and used again at inference) IR crops
               of frames whose modules are mostly landscape are rotated 90 degrees. In the training data module
               orientation is confounded with the cause family: of the 196 hotspots in landscape frames, 190 come
               from one flight (G02; 183 latent-crack reasons) and 6 are bypass-diode, while 25 of the 31 diode
               examples are portrait modules with a vertical substring band; without canon a landscape module with
               a horizontal band reads as latent. Portrait frames (all palette frames) get identical inputs.

    python reason_vlm.py train --out ../work/reason_lora                    # all training anomalies
    python reason_vlm.py predict --adapter ../work/reason_lora --sub IN.json --out OUT.json
"""
import argparse
import gc
import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image
from shapely.geometry import Polygon

from common import TRAIN_DIR, TEST_DIR, WORK, crop_quad, image_path, imread_rgb, load_shapes, train_names

BASE = os.path.join(WORK, "pretrained", "vlm", "Qwen3-VL-4B-Instruct")   # Hugging Face: Qwen/Qwen3-VL-4B-Instruct
PAD, SIZE = 0.2, 320
PROMPT_EO = ("這是無人機可見光影像中一片太陽能模組的局部裁切，影像分析系統判定此處為裂紋（crack）。"
             "請觀察影像，用一句繁體中文說明此瑕疵的可能根本原因。")
PROMPT_IR = ("這是無人機熱影像（灰階，越亮越熱）中一片太陽能模組的局部裁切，影像分析系統判定此處為熱點（hotspot）。{eo}"
             "請觀察影像，用一句繁體中文說明此熱點的可能根本原因。")
EO_YES = "第{n}張圖是同一畫面可見光影像中偵測到的破裂區域。"
CTX_TEXT = "第二張圖是同一熱影像較大範圍的裁切，紅框標出該模組，可與鄰近模組比較溫度分布。"
EO_NO = "同一畫面的可見光影像中沒有偵測到破裂。"


# ---------------------------------------------------------------- samples
def _area(points):
    return Polygon(np.asarray(points, float).reshape(-1, 2)).buffer(0).area


def _landscape(points):
    """True if the long side of the polygon's minimum-area rectangle is closer to horizontal."""
    r = Polygon(np.asarray(points, float).reshape(-1, 2)).minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords, float)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    long_side = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return bool(abs(long_side[0]) > abs(long_side[1]))


def frame_landscape(polys):
    """True if most module polygons of a frame are landscape (frame-level, so modules cut by the image border do
    not flip the decision)."""
    v = [_landscape(p) for p in polys]
    return bool(v) and float(np.mean(v)) > 0.5


def make_item(mod, img_key, points, eo_key=None, eo_cracks=(), reason=None, **meta):
    """One anomaly. img_key / eo_key: paths relative to the dataset root (train/... or test/...)."""
    big = max(eo_cracks, key=_area) if eo_cracks else None
    return dict(meta, mod=mod, key=img_key, points=points, eo_key=eo_key, eo_points=big, reason=reason)


def train_items(names=None):
    """Every crack / hotspot of the training set with its reason."""
    items = []
    for n in names or train_names():
        eo = [s for s in load_shapes("EO", n) if s["label"] == "crack"]
        for s in eo:
            items.append(make_item("EO", "train/EO/image/%s.jpg" % n, s["points"], reason=(s["reason"] or "").strip(), name=n))
        ir = load_shapes("IR", n)
        rot = frame_landscape([s["points"] for s in ir])
        for s in ir:
            if s["label"] == "hotspot":
                items.append(make_item("IR", "train/IR/image/%s.jpg" % n, s["points"], "train/EO/image/%s.jpg" % n,
                                       [c["points"] for c in eo], reason=(s["reason"] or "").strip(), name=n, rot=rot))
    return items


def submission_items(sub):
    """(key, object index, item) for every crack / hotspot of a submission; EO evidence = the submission's cracks."""
    out = []
    for k in sorted(sub):
        rot = None
        for j, o in enumerate(sub[k]):
            if o["label"] == "crack":
                out.append((k, j, make_item("EO", k, o["points"])))
            elif o["label"] == "hotspot":
                if rot is None:
                    rot = frame_landscape([p["points"] for p in sub[k]])
                ek = k.replace("/IR/", "/EO/")
                out.append((k, j, make_item("IR", k, o["points"], ek, [c["points"] for c in sub.get(ek, []) if c["label"] == "crack"],
                                            rot=rot)))
    return out


class Images:
    """Image cache; IR palette frames are mapped to grayscale."""

    def __init__(self):
        self.c = {}

    def get(self, key, ir=False):
        if key not in self.c:
            root = os.path.dirname(TRAIN_DIR if key.startswith("train/") else TEST_DIR)
            img = imread_rgb(os.path.join(root, key))
            if ir:
                from ir_palette import normalize_ir
                img = normalize_ir(img)
            self.c[key] = img
        return self.c[key]


def crop_outlined(img, points, pad, out):
    """Wider crop around a polygon (relative padding, like crop_quad) with the polygon drawn in red."""
    import cv2
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    H, W = img.shape[:2]
    X0, Y0 = int(max(0, np.floor(x0 - pad * w))), int(max(0, np.floor(y0 - pad * h)))
    X1, Y1 = int(min(W, np.ceil(x1 + pad * w))), int(min(H, np.ceil(y1 + pad * h)))
    c = cv2.resize(img[Y0:Y1, X0:X1], (out, out), interpolation=cv2.INTER_AREA).copy()
    q = (pts - [X0, Y0]) * [out / max(X1 - X0, 1), out / max(Y1 - Y0, 1)]
    cv2.polylines(c, [np.round(q).astype(np.int32)], True, (255, 0, 0), 2)
    return c


def inputs(item, cache, ctx=0.0, canon=False, scale=1.0):
    """(PIL images, prompt) of an item. ctx > 0: IR hotspots also get a wider crop (padding ctx) with the panel
    outlined, so the model can compare it with its neighbours. canon: the IR crops of landscape frames
    (item["rot"]) are rotated 90 degrees (module orientation, see the module docstring); EO evidence is not.
    scale < 1 (training augmentation only): the IR image is downsampled first, so the module looks like one in a
    far view (the crops are then resized to SIZE as usual)."""
    if item["mod"] == "EO":
        return [Image.fromarray(crop_quad(cache.get(item["key"]), item["points"], pad=PAD, out=SIZE))], PROMPT_EO
    ir = cache.get(item["key"], ir=True)
    pts = item["points"]
    if scale < 1.0:
        import cv2
        ir = cv2.resize(ir, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        pts = (np.asarray(pts, float).reshape(-1, 2) * scale).tolist()
    ims = [Image.fromarray(crop_quad(ir, pts, pad=PAD, out=SIZE))]
    text = ""
    if ctx > 0:
        ims.append(Image.fromarray(crop_outlined(ir, pts, ctx, SIZE)))
        text = CTX_TEXT
    if canon and item.get("rot"):
        ims = [im.transpose(Image.ROTATE_90) for im in ims]
    if item["eo_points"] is not None:
        ims.append(Image.fromarray(crop_quad(cache.get(item["eo_key"]), item["eo_points"], pad=PAD, out=SIZE)))
        return ims, PROMPT_IR.format(eo=text + EO_YES.format(n="三" if ctx > 0 else "二"))
    return ims, PROMPT_IR.format(eo=text + EO_NO)


def _messages(n_img, prompt):
    return [{"role": "user", "content": [{"type": "image"}] * n_img + [{"type": "text", "text": prompt}]}]


# ---------------------------------------------------------------- model
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_base(base=BASE):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from vlm_filter import fast_patch_conv3d, vlm_dtype
    fast_patch_conv3d()
    proc = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=vlm_dtype(), device_map={"": 0})
    return proc, model


def _encode(proc, ims, prompt, answer=None):
    text = proc.apply_chat_template(_messages(len(ims), prompt), tokenize=False, add_generation_prompt=True)
    if answer is None:
        return proc(text=[text], images=ims, return_tensors="pt")
    full = proc(text=[text + answer + "<|im_end|>"], images=ims, return_tensors="pt")
    n_prompt = proc(text=[text], images=ims, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    full["labels"] = labels
    return full


def is_diode(reason):
    return "二極體" in (reason or "")


def module_long_side(points):
    """Long side (px) of the polygon's minimum-area rectangle."""
    r = Polygon(np.asarray(points, float).reshape(-1, 2)).minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords, float)[:4]
    return float(max(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))))


def train(items, out, epochs=2, lr=2e-4, rank=16, accum=8, seed=0, base=BASE, diode_x=1, ctx=0.0, canon=False,
          far_p=0.0, far_min=24.0, log=print):
    """LoRA on the language model's attention and MLP projections (vision tower frozen); loss on the answer only.
    diode_x: repeat the bypass-diode hotspots (31 of 796 training anomalies) this many times per epoch.
    canon: rotate the IR crops of landscape frames (see inputs); stored in train_config.json for inference.
    far_p: scale augmentation -- each IR hotspot, with probability far_p per epoch, is shown as in a far view: the
    image is downsampled so that the module's long side becomes uniform in [far_min, its own length] px. In the
    training data module size is confounded with the cause family (the latent-crack flight G02 has tiny modules,
    the bypass-diode and broken-board flights large ones); test frames include far views of other causes."""
    from peft import LoraConfig, get_peft_model
    seed_all(seed)
    items = [it for it in items for _ in range(diode_x if it["mod"] == "IR" and is_diode(it["reason"]) else 1)]
    proc, model = load_base(base)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * int(np.ceil(len(items) / accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    cache = Images()
    rng = np.random.RandomState(seed)
    rng_far = np.random.RandomState(seed + 1000)                          # separate stream: same order as far_p 0
    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        order = rng.permutation(len(items))
        run = []
        for i, idx in enumerate(order):
            scale = 1.0
            if far_p > 0 and items[idx]["mod"] == "IR":
                u, v = rng_far.rand(2)                                   # always drawn: reproducible stream
                L = module_long_side(items[idx]["points"])
                if u < far_p and L > far_min:
                    scale = (far_min + v * (L - far_min)) / L
            ims, prompt = inputs(items[idx], cache, ctx, canon, scale)
            batch = _encode(proc, ims, prompt, items[idx]["reason"]).to(model.device)
            loss = model(**batch).loss
            (loss / accum).backward()
            run.append(loss.item())
            if (i + 1) % accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    log("  epoch %d step %d/%d loss %.3f (%.0f s)" % (ep + 1, step, steps, np.mean(run[-80:]), time.time() - t0), flush=True)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    cfg = dict(n=len(items), epochs=epochs, lr=lr, rank=rank, accum=accum, seed=seed, base=os.path.basename(base),
               pad=PAD, size=SIZE, diode_x=diode_x, ctx=ctx)
    if canon:                                                            # absent = False (older adapters)
        cfg["canon"] = True
    if far_p > 0:                                                        # training-only augmentation
        cfg.update(far_p=far_p, far_min=far_min)
    with open(os.path.join(out, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()


def adapter_inputs(adapter):
    """(ctx, canon) the adapter was trained with (train_config.json)."""
    with open(os.path.join(adapter, "train_config.json"), encoding="utf-8") as f:
        c = json.load(f)
    return c.get("ctx", 0.0), bool(c.get("canon", False))


def generate(items, adapter, base=BASE, max_new_tokens=64, beams=1, log=print):
    """Reason candidates for every item: beams = 1 -> [greedy sentence]; beams = N -> the N beam-search hypotheses
    (best first). Deterministic either way."""
    from peft import PeftModel
    ctx, canon = adapter_inputs(adapter)                                 # same inputs as in training
    proc, model = load_base(base)
    model = PeftModel.from_pretrained(model, adapter).eval()
    cache, out, t0 = Images(), [], time.time()
    for i, it in enumerate(items):
        ims, prompt = inputs(it, cache, ctx, canon)
        batch = _encode(proc, ims, prompt).to(model.device)
        with torch.no_grad():
            ids = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, num_beams=beams,
                                 num_return_sequences=beams)
        n = batch["input_ids"].shape[1]
        out.append([proc.tokenizer.decode(x[n:], skip_special_tokens=True).strip() for x in ids])
        if (i + 1) % 100 == 0:
            log("  generated %d / %d (%.2f s each)" % (i + 1, len(items), (time.time() - t0) / (i + 1)), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


_SCORER = None


def bert_scorer():
    """BERTScore as the competition computes it (bert-base-chinese, layer 8, zh baseline rescale)."""
    global _SCORER
    if _SCORER is None:
        from bert_score import BERTScorer
        _SCORER = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
    return _SCORER


def mbr(cands):
    """Minimum-Bayes-risk choice among one item's own candidates: the hypothesis with the highest mean BERTScore F1
    against the other hypotheses (ties -> earlier = higher beam score)."""
    u = list(dict.fromkeys(c for c in cands if c))
    if len(u) <= 1:
        return u[0] if u else cands[0]
    w = np.array([sum(c == x for c in cands) for x in u], float)          # duplicates count with their multiplicity
    F = bert_scorer().score([a for a in u for _ in u], [b for _ in u for b in u], batch_size=256)[2].numpy().reshape(len(u), len(u))
    np.fill_diagonal(F, 1.0)
    util = (F * w[None]).sum(1) - 1.0                                    # exclude one copy of itself
    return u[int(np.argmax(util))]


def _file_md5(path):
    import hashlib
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _item_key(k, it, adapter_md5, beams, canon=False):
    """Cache key of one item's sentence: everything its inputs depend on (the rotation flag only matters, and only
    enters the key, for canon adapters, so the keys of older adapters are unchanged)."""
    import hashlib
    fields = [k, it["mod"], it["points"], it["eo_key"], it["eo_points"], adapter_md5, beams]
    if canon:
        fields.append(bool(it.get("rot")))
    return hashlib.md5(json.dumps(fields).encode()).hexdigest()


def _item_cache_path(adapter, beams, cache_dir):
    return os.path.join(cache_dir, "reason_items_%s_b%d.json" % (_file_md5(os.path.join(adapter, "adapter_model.safetensors"))[:8], beams))


def describe(sub, adapter=os.path.join(WORK, "reason_lora"), beams=8, cache_dir=os.path.join(WORK, "cache"), log=print):
    """Copy of sub where every crack / hotspot carries its generated reason; returns (sub, number described).
    Each sentence is cached on its own (work/cache/reason_items_<adapter md5>_b<beams>.json), keyed by the item's
    image key, geometry and EO evidence: generation runs one item at a time and is deterministic (beam search, MBR
    among the item's own hypotheses), so a sentence does not depend on the other items, and a changed submission
    only generates its new items. A run from an empty cache gives the same sentences."""
    import copy
    todo = submission_items(sub)
    amd5 = _file_md5(os.path.join(adapter, "adapter_model.safetensors"))
    canon = adapter_inputs(adapter)[1]
    path = _item_cache_path(adapter, beams, cache_dir)
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cache = json.load(f)
    keys = [_item_key(k, it, amd5, beams, canon) for k, _, it in todo]
    miss = [i for i, kk in enumerate(keys) if kk not in cache]
    if miss:
        log("  reasons: generating %d of %d sentences (beams %d) ..." % (len(miss), len(todo), beams))
        cands = generate([todo[i][2] for i in miss], adapter, beams=beams, log=log)
        for i, c in zip(miss, cands):
            cache[keys[i]] = mbr(c) if beams > 1 else c[0]
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
    else:
        log("  reasons: all %d cached in %s" % (len(todo), os.path.relpath(path, os.path.dirname(WORK))))
    out = copy.deepcopy(sub)
    for (k, j, _), kk in zip(todo, keys):
        out[k][j]["reason"] = cache[kk]
    assert all(o.get("reason") for v in out.values() for o in v if o["label"] in ("crack", "hotspot"))
    return out, len(todo)


def seed(sub, adapter, beams=8, cache_dir=os.path.join(WORK, "cache")):
    """Fill the item cache from a submission whose reasons were written by `adapter` with `beams` (a shortcut only:
    the same sentences come out of generation)."""
    amd5 = _file_md5(os.path.join(adapter, "adapter_model.safetensors"))
    canon = adapter_inputs(adapter)[1]
    path = _item_cache_path(adapter, beams, cache_dir)
    cache = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    n = 0
    for k, j, it in submission_items(sub):
        r = sub[k][j].get("reason")
        if r:
            cache.setdefault(_item_key(k, it, amd5, beams, canon), r)
            n += 1
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    return n, len(cache)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--out", default=os.path.join(WORK, "reason_lora"))
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--diode_x", type=int, default=4)
    t.add_argument("--ctx", type=float, default=0.0, help="padding of the extra context crop of IR hotspots (0 = none)")
    t.add_argument("--canon", action="store_true", help="rotate the IR crops of landscape frames (module docstring)")
    t.add_argument("--far_p", type=float, default=0.0, help="scale augmentation probability per IR item and epoch")
    t.add_argument("--far_min", type=float, default=24.0, help="smallest module long side (px) of the scale augmentation")
    p = sp.add_parser("predict")
    p.add_argument("--adapter", default=os.path.join(WORK, "reason_lora"))
    p.add_argument("--sub", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--beams", type=int, default=8, help="1 = greedy; N = minimum-Bayes-risk choice among N beams")
    s = sp.add_parser("seed", help="fill the per-item reason cache from a submission written by this adapter")
    s.add_argument("--adapter", default=os.path.join(WORK, "reason_lora"))
    s.add_argument("--sub", required=True)
    s.add_argument("--beams", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "train":
        items = train_items()
        print("training anomalies: %d" % len(items))
        train(items, a.out, a.epochs, a.lr, a.rank, seed=a.seed, diode_x=a.diode_x, ctx=a.ctx, canon=a.canon,
              far_p=a.far_p, far_min=a.far_min)
        return
    with open(a.sub, encoding="utf-8") as f:
        sub = json.load(f)
    if a.cmd == "seed":
        n, total = seed(sub, a.adapter, a.beams)
        print("seeded %d sentences; cache now holds %d" % (n, total))
        return
    sub, n = describe(sub, a.adapter, a.beams)
    print("described %d anomalies" % n)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
