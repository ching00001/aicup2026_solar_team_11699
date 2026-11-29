# -*- coding: utf-8 -*-
"""Training: config -> every weight file an inference config needs.

    python run_train.py --config configs/train_final.yaml   # weights of the final submission (run_final.py), ~17 h
    python run_train.py                                     # configs/train.yaml: also every experiment generation
    python run_train.py --config configs/train_final.yaml --dry_run

Stages run in order and are skipped when their output exists. Every output gets a record
(<output>.train.json) with the exact commands that produced it. If an output exists but its record
shows different commands, the run stops instead of silently reusing it: change the tag / name in
the config, or delete the file. Outputs made before records existed are reused with a warning;
--record_existing writes records for them (only if you know they were made with these settings).

Pseudo-labels are fully automatic (no manual labelling). The index files and work/crops/IR_pseudo
are the self-made training data handed in with the code. A generation's pseudo labels come from the
previous generation (or `from: <tag>`), scored on the pseudo_seg detections, or from an ensemble
teacher (`from: [tags], seg: <seg name>`): every seed of those generations on that model's detections.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
WORK = os.path.join(ROOT, "work")


def w(*p):
    return os.path.join(WORK, *p)


def stages(cfg):
    """[(stage name, output file, [commands])]; a command is [script, args...] run with python in src/."""
    out = []
    sp = cfg["splits"]
    out.append(("splits", w("splits.json"), [["make_splits.py", "--thr", str(sp["thr"]), "--seed", str(sp["seed"])]]))
    out.append(("palette", w("ironbow_lut.npy"), [["ir_palette.py", "--fit"]]))
    out.append(("prep", w("crops", "index.csv"), [["prep_yolo.py"], ["prep_crops.py"]]))
    for name, s in cfg["seg"].items():
        cmd = ["train_yolo.py", "--mod", s["mod"], "--model", s["model"], "--imgsz", str(s["imgsz"]),
               "--batch", str(s["batch"]), "--epochs", str(s["epochs"]), "--name", name] + (["--full"] if s["full"] else [])
        out.append(("seg " + name, w("runs", name, "weights", "best.pt"), [cmd]))
    v1 = cfg.get("seg_v1")
    if v1:  # whole-image 2-class IR segmenter (train IR only) for the gray_v1 post-processing rule
        out.append(("seg " + v1["name"], w("runs", v1["name"], "weights", "best.pt"),
                    [["prep_yolo_2c.py"],
                     ["train_yolo.py", "--mod", "IR", "--model", w("runs", v1["init"], "weights", "best.pt"),
                      "--data", w("yolo_IR2c", "data_full.yaml"), "--imgsz", str(v1["imgsz"]), "--batch", str(v1["batch"]),
                      "--epochs", str(v1["epochs"]), "--name", v1["name"]]]))
    e = cfg["eo_cls"]
    out.append(("cls EO", w("cls_EO.pt"), [["train_cls.py", "--mod", "EO", "--arch", e["arch"], "--size", str(e["size"]),
                                            "--lr", str(e["lr"]), "--batch", str(e["batch"])]]))
    for gen in cfg.get("eo_gens", []):  # further EO crack classifiers on train+val (no pseudo labels)
        for s in gen["seeds"]:
            out.append(("cls EO {}{}".format(gen["tag"], s), w("cls_EO_{}{}_full.pt".format(gen["tag"], s)),
                        [["train_cls.py", "--mod", "EO", "--arch", gen["arch"], "--size", str(gen["size"]),
                          "--lr", str(gen["lr"]), "--batch", str(gen["batch"]), "--full", "--seed", str(s),
                          "--tag", "{}{}".format(gen["tag"], s)]]))
    tun = cfg.get("external", {}).get("tunghai")
    if tun:  # external labelled palette panels (src/prep_tunghai.py), cut for both crop roots at once
        out.append(("tunghai", w("crops", "tunghai_index.csv"),
                    [["prep_tunghai.py", "--pads", "0.2", "0.5", "--roots", "crops", "crops_ctx",
                      "--max_pos", str(tun["max_pos"]), "--neg", str(tun["neg"])]]))
    ir = cfg["ir_cls"]

    def base(gen):  # a generation may override arch / size / lr / batch
        return ["--mod", "IR", "--arch", gen.get("arch", ir["arch"]), "--size", str(gen.get("size", ir["size"])),
                "--lr", str(gen.get("lr", ir["lr"])), "--batch", str(gen.get("batch", ir["batch"])), "--full"]

    pseudo_seg = w("runs", ir["pseudo_seg"], "weights", "best.pt")
    gens = ir["generations"]

    def ckpt(tag, s):
        return w("cls_IR_{}{}_full.pt".format(tag, s))

    def source(g):
        return gens[g]["pseudo"].get("from") or gens[g - 1]["tag"]

    by_tag = {gen["tag"]: gen for gen in gens}

    def teacher(members, seg):
        """Ensemble teacher: every seed of the `members` generations scores the detections of `seg`."""
        name = "t_{}_{}".format("_".join(members), seg)
        ck = [ckpt(t, s) for t in members for s in by_tag[t].get("seeds", ir["seeds"])]
        tags = ["{}_{}".format(name, i) for i in range(len(ck))]
        cmds = [["predict.py", "raw", "--split", "test", "--mods", "IR", "--raw_tag", tags[0],
                 "--seg_IR", w("runs", seg, "weights", "best.pt"), "--cls_IR", ck[0]]]
        cmds += [["predict.py", "rescore", "--split", "test", "--raw_tag", tags[0], "--tag", t, "--cls_IR", c]
                 for t, c in zip(tags[1:], ck[1:])]
        cmds.append(["predict.py", "ensemble", "--split", "test", "--members"] + tags + ["--tag", name + "ens"])
        return name, ("score " + name, w("raw_test_{}ens.pkl".format(name)), cmds)

    sources = {source(g) for g, gen in enumerate(gens) if gen.get("pseudo") and isinstance(source(g), str)}
    teachers = set()
    roots = {"crops"}
    for g, gen in enumerate(gens):
        tag, seeds = gen["tag"], gen.get("seeds", ir["seeds"])
        pad, root = gen.get("pad", 0.2), gen.get("root", "crops")
        crop_args = [] if (pad, root) == (0.2, "crops") else ["--pad", str(pad), "--root", root]
        if root not in roots:  # GT panel crops with this padding
            out.append(("prep " + root, w(root, "index.csv"),
                        [["prep_crops.py", "--pad", str(pad), "--root", root, "--mods", "IR"]]))
            roots.add(root)
        extra = []
        if gen.get("pseudo"):
            p = gen["pseudo"]
            src = source(g)
            if isinstance(src, list):  # ensemble teacher on the detections of p["seg"]
                src, stage = teacher(src, p["seg"])
                if src not in teachers:
                    out.append(stage)
                    teachers.add(src)
            opt = (["--soft_pal_end", str(p["soft_pal_end"])] if p.get("soft_pal_end") else []) + \
                  (["--sub", p["sub"]] if p.get("sub") else [])
            out.append(("pseudo " + tag, w(p["index"]),
                        [["pseudo_label.py", "--tag", src + "ens", "--pos_pal", str(p["pos_pal"]),
                          "--pos_gray", str(p["pos_gray"]), "--out_index", p["index"]] + opt + crop_args]))
            extra = ["--extra_index", p["index"]] + gen.get("extra", [])
        noise = ["--drop_path", str(gen["drop_path"])] if gen.get("drop_path") else []
        noise += ["--colorize"] if gen.get("colorize") else []
        noise += ["--lp_epochs", str(gen["lp_epochs"])] if gen.get("lp_epochs") else []
        noise += ["--contrast_aug", str(gen["contrast_aug"])] if gen.get("contrast_aug") else []
        noise += ["--grad_ckpt"] if gen.get("grad_ckpt") else []
        for s in seeds:
            out.append(("cls IR {}{}".format(tag, s), ckpt(tag, s),
                        [["train_cls.py"] + base(gen) + ["--seed", str(s), "--tag", "{}{}".format(tag, s)] + extra +
                         crop_args + noise]))
        if tag in sources:  # score the pseudo-label detections with this generation, average the seeds
            if g == 0:
                cmds = [["predict.py", "raw", "--split", "test", "--mods", "IR", "--raw_tag", tag,
                         "--seg_IR", pseudo_seg, "--cls_IR", ckpt(tag, seeds[0])]]
            else:
                cmds = [["predict.py", "rescore", "--split", "test", "--raw_tag", gens[0]["tag"], "--tag", tag,
                         "--cls_IR", ckpt(tag, seeds[0])]]
            cmds += [["predict.py", "rescore", "--split", "test", "--raw_tag", tag, "--tag", "{}{}".format(tag, s),
                      "--cls_IR", ckpt(tag, s)] for s in seeds[1:]]
            cmds.append(["predict.py", "ensemble", "--split", "test", "--members", tag] +
                        ["{}{}".format(tag, s) for s in seeds[1:]] + ["--tag", tag + "ens"])
            out.append(("score " + tag, w("raw_test_{}ens.pkl".format(tag)), cmds))
    if cfg.get("panel_types"):  # visual type space of add_types: PCA + k-means on the final run's predicted palette panels
        out.append(("panel types", w("types_k8.npz"), [["panel_types.py", "fit"]]))
    rv = cfg.get("reason_vlm")
    if rv:  # root-cause text generator: LoRA on Qwen3-VL-4B-Instruct, all training anomalies (src/reason_vlm.py)
        ctx = rv.get("ctx", 0)
        name = "reason_lora_c%s" % str(ctx).replace(".", "") if ctx else "reason_lora"   # ctx 1.5 -> reason_lora_c15
        extra = []
        if rv.get("canon"):     # orientation canonicalisation (11/19) -> reason_lora_c15o
            name += "o"
            extra += ["--canon"]
        if rv.get("far_p"):     # scale augmentation (11/19) -> reason_lora_c15os
            name += "s"
            extra += ["--far_p", str(rv["far_p"]), "--far_min", str(rv.get("far_min", 24))]
        out.append(("reason_vlm", w(name, "adapter_model.safetensors"),
                    [["reason_vlm.py", "train", "--out", w(name), "--epochs", str(rv["epochs"]), "--lr", str(rv["lr"]),
                      "--rank", str(rv["rank"]), "--diode_x", str(rv["diode_x"]), "--seed", str(rv["seed"])] +
                     (["--ctx", str(ctx)] if ctx else []) + extra]))
    return out


def portable(cmds):
    """Commands with repository paths made relative, so records compare across machines."""
    return [[a.replace(ROOT, ".").replace("\\", "/") for a in c] for c in cmds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "train.yaml"))
    ap.add_argument("--dry_run", action="store_true", help="list the stages and their state only")
    ap.add_argument("--record_existing", action="store_true",
                    help="write records for existing outputs that have none (no training)")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    t0 = time.time()
    for name, out, cmds in stages(cfg):
        rec_path = out + ".train.json"
        want = {"stage": name, "commands": portable(cmds)}
        rec = None
        if os.path.exists(rec_path):
            with open(rec_path, encoding="utf-8") as f:
                rec = json.load(f)
        if os.path.exists(out):
            if rec is not None and rec["commands"] != want["commands"]:
                sys.exit("[stop] {}: {} exists but was made with other settings ({}). Change the tag/name in "
                         "the config or delete the file.".format(name, os.path.relpath(out, ROOT), rec_path))
            if rec is None and args.record_existing:
                with open(rec_path, "w", encoding="utf-8") as f:
                    json.dump(dict(want, note="recorded for an existing output"), f, ensure_ascii=False, indent=1)
            print("[skip] {}{}".format(name, "" if rec else " (no record: made before run_train.py kept records)"))
            continue
        print("[{:6.1f} min] {}{}".format((time.time() - t0) / 60, name, " (dry run)" if args.dry_run else ""),
              flush=True)
        if args.dry_run or args.record_existing:
            continue
        for c in cmds:
            print("  $ python", " ".join(portable([c])[0]), flush=True)
            subprocess.run([sys.executable] + c, cwd=SRC, check=True)
        with open(rec_path, "w", encoding="utf-8") as f:
            json.dump(dict(want, finished=time.strftime("%Y-%m-%d %H:%M:%S")), f, ensure_ascii=False, indent=1)
    print("done in {:.1f} h -> python run_final.py".format((time.time() - t0) / 3600))


if __name__ == "__main__":
    main()
