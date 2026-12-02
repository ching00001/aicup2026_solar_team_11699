# -*- coding: utf-8 -*-
"""Final submission in one command: model pipeline (configs/exp/qllxh_dio.yaml) + the rule-based post-processing
of src/postprocess.py. Writes submissions/final.json (+ final.manifest.json) and runs the official format check.

    python run_final.py                      # the final submission
    python run_final.py --verify             # also compare every step with the files uploaded to the leaderboard

Every step prints its counts and the md5 of the submission after it. The model stages are cached by content hash
(src/pipeline.py), so a rerun only recomputes the post-processing (~15 min, most of it the exact EO registration of
crack_views; gray_split takes ~2 min; sp_noov + geom3 ~0.3 min). In `reasons`, the fine-tuned VLM writes the root cause
of every crack / hotspot (src/reason_vlm.py; ~80 min on an RTX 5060 Ti from an empty cache, each sentence cached by its
input content in work/cache/reason_items_*.json, so a changed submission only generates its new items). `sp_noov`,
`geom3` and the merged-box / island steps after them (`eo_split`, `eo_bar`, `eo_islands`, `tiny_split`,
`eo_residual`; ~4 min) run after `reasons` so all cached anomaly crop keys and sentences stay untouched. `seq_trim` (the
last step, ~15 min: EO SIFT same-place pairs + IR registration) only relabels hotspots, polygons unchanged.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

V1_WEIGHTS = os.path.join(ROOT, "work", "runs", "seg_IR2c", "weights", "best.pt")
# md5 of the leaderboard files after each step (解決方案.md); the crack steps run after the merges here, so from
# "merge" on the reference is compared per image instead (labels of EO objects and IR geometry commute)
REF = {"model": "2acf5328", "gray_v1": "5befb30e", "overexposed": "40e3346e", "gray_pair": "12a05b23",
       "warm_pair_2": "f0251a73", "warm_pair_10": "04b929bf", "crack_views": "1402f66a", "gray_split": "31b50ff8",
       "gray_fill": "d6cd5494", "reasons": "f6c0ae17", "sp_noov": "83877714", "geom3": "a250c76b",
       "eo_split": "63bdbbd7", "eo_bar": "a19409aa", "eo_islands": "a5bc4b00", "tiny_split": "bc1dfbed",
       "eo_residual": "d50badac", "seq_trim": "ef8c2870"}
# the uploaded final before gray_split (LB 0.9139674, 11/12): the new final may differ only in the gray_split frames
REF_FINAL = os.path.join(ROOT, "submissions", "final_1402f66a_presplit.json")
# the uploads of 11/19: addDM20 (= delR25 file + add_types ranks 1-20, LB 0.9149545) may differ from reasons_sub only
# in the gray_fill / uniform_bright frames and the frames of add_types ranks 21-40, delUB10 (= c9008b2b + uniform_bright)
# only in the add_types frames; the 11/22 upload types2 (= 43d21f48 + add_types ranks 21-40, LB 0.9152835) in none
REF_ADD = os.path.join(ROOT, "submissions", "final_64be5430_addDM20.json")
REF_UB = os.path.join(ROOT, "submissions", "final_c9008b2b_delUB10.json")
REF_TYPES2 = os.path.join(ROOT, "submissions", "final_43d21f48_types2.json")
# the 11/24 and 11/25 uploads: spnoov (LB 0.9153386) and geom3 (LB 0.9154136)
REF_SPNOOV = os.path.join(ROOT, "submissions", "final_f6c0ae17_spnoov.json")
REF_GEOM3 = os.path.join(ROOT, "submissions", "final_83877714_geom3.json")
# the 11/28-29 probes: eosplit85 (LB 0.9157947) and the geometry bundle (= eosplit116 + eo_bar + eo_islands), uploaded
# on 11/29 with 4 extra gray hotspots (final_a5bc4b00_gray4.json, LB 0.9154851; the 4 were rejected): the submission
# after eo_islands must equal the bundle, and the final may differ from it only in the tiny_split frames
REF_BUNDLE = os.path.join(ROOT, "submissions", "final_63bdbbd7_bar15_isl44.json")
# the 11/29 final bc1dfbed (LB 0.9160633, = the submission after tiny_split) and the 11/30 probe eov3 (= bc1dfbed +
# eo_residual, LB 0.9164360): the submission after eo_residual must equal eov3 exactly
REF_EOV3 = os.path.join(ROOT, "submissions", "final_bc1dfbed_eov3.json")
# the 12/03 probe seq15 (= d50badac + seq_trim, LB 0.9170661): the final must equal it exactly
REF_SEQ15 = os.path.join(ROOT, "submissions", "final_d50badac_rm_seq15.json")
# root-cause text generator (src/reason_vlm.py): LoRA adapter from run_train.py (ctx 1.5 + canon + scale augmentation,
# 11/19), MBR over 8 beam hypotheses. Replaced reason_lora_c15 on 11/22, after final_43d21f48_canon.json (the same
# geometry and labels with these sentences) scored exactly the final's Public columns on 11/21 (0.9149545, F1_TEXT 1.0)
REASON_ADAPTER = os.path.join(ROOT, "work", "reason_lora_c15os")
REASON_BEAMS = 8
# that upload (43d21f48 + these sentences): the new final must equal it image for image, reasons included, except the
# frames of add_types ranks 21-40 (the other uploads carry reason_lora_c15 sentences: compared by labels and points only)
REF_CANON = os.path.join(ROOT, "submissions", "final_43d21f48_canon.json")


def geometry(objs):
    """Labels and points of one image's objects (reasons left out)."""
    return None if objs is None else [(o["label"], o["points"]) for o in objs]


def md5(sub):
    return hashlib.md5(json.dumps(sub, ensure_ascii=False).encode("utf-8")).hexdigest()


def panel_groups(manifest, rows):
    """Visual type group of every IR row (src/panel_types.py); the generic DINOv2 features are cached by content."""
    import panel_types as pt
    import postprocess as pp
    import train_cls
    from pipeline import cached, code_fp, versions
    spec = {"det": manifest["stage_keys"]["det_IR"], "conf": pp.CONF, "arch": pt.ARCH, "size": pt.SIZE,
            "code": code_fp(pt.features, ["panel_types.py", "common.py", "ir_palette.py"],
                            [train_cls.build_tf, train_cls.make_model, train_cls.norm_stats]),
            "env": versions("torch", "timm", "torchvision", "PIL", "cv2")}
    F, _ = cached("types", spec, lambda: pt.features(rows))
    return pt.group_names(pt.assign(F))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "exp", "qllxh_dio.yaml"))
    ap.add_argument("--name", default="final")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    import torch

    import postprocess as pp
    from common import MODS, sub_key, test_names
    if not torch.cuda.is_available() and not os.environ.get("AICUP_FP16"):
        # CPU-only verification (e.g. CUDA_VISIBLE_DEVICES=""): match the bf16 cache keys written on RTX 5060 Ti / L4
        import predict
        import vlm_filter
        predict.AMP = torch.bfloat16
        vlm_filter.vlm_dtype = lambda: torch.bfloat16
    from pipeline import load_config, run

    cfg = load_config(a.config, [])
    sub, manifest = run(cfg)
    assert cfg["ir"]["conf"] == pp.CONF and cfg["ir"]["count_gray"] == pp.GRAY_TOP
    rows = pp.load_rows(manifest)
    palette = pp.palette_flags(manifest)
    diode = cfg["reasons"]["hotspot_gray"]
    latent = cfg["reasons"]["hotspot"]
    log = []

    def step(name, new, n):
        nonlocal sub
        sub = new
        h = md5(sub)
        ok = "" if not a.verify or name not in REF else ("  OK" if h[:8] == REF[name] else "  MISMATCH (expected %s)" % REF[name])
        log.append(dict(step=name, changed=n, md5=h[:8]))
        print("%-14s %4d changed  md5 %s%s" % (name, n, h[:8], ok), flush=True)
    t0 = time.time()
    step("model", sub, 0)
    gray = [r for r in rows if not r["pal"]]
    picks = pp.gray_v1_picks(sub, rows, pp.v1_scores(gray, V1_WEIGHTS))
    step("gray_v1", pp.relabel(sub, rows, picks, diode), len(picks))
    picks = pp.overexposed_picks(rows)
    step("overexposed", pp.relabel(sub, rows, picks, latent), len(picks))
    picks = pp.gray_pair_picks(sub, rows)
    step("gray_pair", pp.relabel(sub, rows, picks, diode), len(picks))
    picks = pp.warm_pair_picks(sub, rows, frank=1, single_gap=15)
    step("warm_pair_2", pp.relabel(sub, rows, picks, diode), len(picks))
    picks = pp.warm_pair_picks(sub, rows, frank=9)
    step("warm_pair_10", pp.relabel(sub, rows, picks, diode), len(picks))
    step("merge", *pp.merge(sub, palette))
    step("merge_wide", *pp.merge(sub, palette, max_frac=0.6, allow_rect=True, hull_rect=0.90, rounds=3, assign="improve"))
    picks = pp.palette_crack_picks(sub, palette)
    step("palette_crack", pp.set_labels(sub, to_sp=picks), len(picks))
    picks = pp.crack_view_picks(sub, palette)
    print("  crack views:", picks)
    step("crack_views", pp.set_labels(sub, to_crack=picks), len(picks))
    new, n, info = pp.gray_split(sub, palette, {k: v for k, v in cfg["ir_render"].items() if k != "workers"})
    print("  gray split:", info)
    step("gray_split", new, n)
    split_sub = sub
    new, n, fill_info = pp.gray_fill(sub, palette, {k: v for k, v in cfg["ir_render"].items() if k != "workers"})
    print("  gray fill:", fill_info)
    step("gray_fill", new, n)
    fill_frames = {k for k in sub if sub[k] is not split_sub[k]}
    step("right_trim", *pp.right_trim(sub, rows))
    before = sub
    groups = panel_groups(manifest, rows)
    step("add_types", *pp.add_types(sub, rows, groups, latent))
    add_frames = {k for k in sub if sub[k] != before[k]}
    # frames of add_types ranks 21-40 (types2, 11/22): where the result differs from the 11/19 rule (ranks 1-20)
    first, _ = pp.add_types(before, rows, groups, latent, k=pp.TYPE_K_FIRST)
    ext_frames = {k for k in sub if sub[k] != first[k]}
    before = sub
    step("uniform_bright", *pp.uniform_bright(sub, palette))
    ub_frames = {k for k in sub if sub[k] != before[k]}
    # root-cause text: the reasons set by the steps above are placeholders; the fine-tuned VLM (src/reason_vlm.py,
    # trained by run_train.py) writes the reason of every crack / hotspot from its image crop and EO evidence
    import reason_vlm
    step("reasons", *reason_vlm.describe(sub, REASON_ADAPTER, REASON_BEAMS))
    reasons_sub = sub
    new, n, sp_info = pp.sp_noov(sub, cfg["ir_render"])
    print("  sp_noov:", sp_info)
    step("sp_noov", new, n)
    spnoov_sub = sub
    new, n, g3_info = pp.geom3(sub, manifest)
    print("  geom3:", g3_info)
    step("geom3", new, n)
    geom3_sub = sub
    for name, fn in (("eo_split", pp.eo_split), ("eo_bar", pp.eo_bar), ("eo_islands", pp.eo_islands)):
        new, n, g_info = fn(sub)
        print("  %s:" % name, g_info)
        step(name, new, n)
    bundle_sub = sub
    new, n, tiny_info = pp.tiny_split(sub, palette)
    print("  tiny_split:", tiny_info)
    step("tiny_split", new, n)
    tiny_frames = {k for k in sub if sub[k] is not bundle_sub[k]}
    tiny_sub = sub
    new, n, res_info = pp.eo_residual(sub)
    print("  eo_residual:", res_info)
    step("eo_residual", new, n)
    eores_sub = sub
    new, n, seq_info = pp.seq_trim(sub, rows, groups, manifest)
    print("  seq_trim:", seq_info)
    step("seq_trim", new, n)

    path = os.path.join(ROOT, "submissions", a.name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    json.dump(dict(manifest, postprocess=log, config_file=os.path.relpath(a.config, ROOT)),
              open(os.path.join(ROOT, "submissions", a.name + ".manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = {k: sum(o["label"] == k for v in sub.values() for o in v) for k in ("crack", "hotspot", "solar_panel")}
    print("%s md5 %s | crack %d hotspot %d solar_panel %d | post-processing %.1f min" % (
        os.path.relpath(path, ROOT), hashlib.md5(open(path, "rb").read()).hexdigest()[:8], n["crack"], n["hotspot"],
        n["solar_panel"], (time.time() - t0) / 60))
    if a.verify and os.path.exists(REF_FINAL):
        ref = json.load(open(REF_FINAL, encoding="utf-8"))
        diff = [k for k in ref if ref[k] != split_sub.get(k)]
        split_frames = [k for k in diff if "/IR/" in k and not palette[os.path.basename(k)[:-4]]]
        print("vs %s: %d of %d images differ (%d of them gray-IR frames changed by gray_split, expected %d)%s" % (
            os.path.basename(REF_FINAL), len(diff), len(ref), len(split_frames), info.get("frames", 0),
            "  OK" if len(diff) == len(split_frames) == info.get("frames", 0) else "  CHECK: %s" % diff[:10]))
    for ref_path, expect, what in ((REF_ADD, fill_frames | ub_frames | ext_frames, "gray_fill + uniform_bright + add_types 21-40"),
                                   (REF_UB, add_frames, "add_types"), (REF_TYPES2, set(), "nothing")):
        if a.verify and os.path.exists(ref_path):
            ref = json.load(open(ref_path, encoding="utf-8"))
            diff = {k for k in ref if geometry(ref[k]) != geometry(reasons_sub.get(k))}
            print("vs %s (at reasons): %d of %d images differ (%s changed %d)%s" % (
                os.path.basename(ref_path), len(diff), len(ref), what, len(expect),
                "  OK" if diff == expect else "  CHECK: %s" % sorted(diff ^ expect)[:10]))
    if a.verify and os.path.exists(REF_CANON):
        ref = json.load(open(REF_CANON, encoding="utf-8"))
        diff = {k for k in ref if ref[k] != reasons_sub.get(k)}
        print("vs %s (uploaded 11/21, reason_lora_c15os sentences, reasons compared too): %d of %d images differ "
              "(add_types 21-40 changed %d)%s" % (os.path.basename(REF_CANON), len(diff), len(ref), len(ext_frames),
                                                  "  OK" if diff == ext_frames else "  CHECK: %s" % sorted(diff ^ ext_frames)[:10]))
    for ref_path, cur_sub in ((REF_SPNOOV, spnoov_sub), (REF_GEOM3, geom3_sub), (REF_BUNDLE, bundle_sub),
                              (REF_EOV3, eores_sub), (REF_SEQ15, sub)):
        if a.verify and os.path.exists(ref_path):
            ref = json.load(open(ref_path, encoding="utf-8"))
            diff = [k for k in ref if ref[k] != cur_sub.get(k)]
            print("vs %s (full exact comparison): %d of %d images differ%s" % (
                os.path.basename(ref_path), len(diff), len(ref), "  OK" if not diff else "  CHECK: %s" % diff[:10]))
    if a.verify and os.path.exists(REF_BUNDLE):
        ref = json.load(open(REF_BUNDLE, encoding="utf-8"))
        diff = {k for k in ref if ref[k] != tiny_sub.get(k)}
        gray_tiny = all("/IR/" in k and not palette[os.path.basename(k)[:-4]] for k in diff)
        print("vs %s (after tiny_split): %d of %d images differ (tiny_split changed %d gray-IR frames)%s" % (
            os.path.basename(REF_BUNDLE), len(diff), len(ref), len(tiny_frames),
            "  OK" if diff == tiny_frames and gray_tiny else "  CHECK: %s" % sorted(diff ^ tiny_frames)[:10]))
    csv_path = os.path.join(ROOT, "work", "test_images.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("filename\n" + "".join(sub_key("test", m, nm) + "\n" for nm in test_names() for m in MODS))
    subprocess.run([sys.executable, os.path.join(ROOT, "9_16_train_set", "make_submission.py"), "--check", path,
                    "--test-images", csv_path], check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    main()
