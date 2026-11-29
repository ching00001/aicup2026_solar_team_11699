# -*- coding: utf-8 -*-
"""Inference: config -> submission (submissions/<name>.json + submissions/<name>.manifest.json).

    python run_infer.py                                     # configs/infer.yaml (official)
    python run_infer.py --config configs/infer_4vlm.yaml    # an experiment = another config file
    python run_infer.py --set ir.count_palette=1205         # one-off override (output name gets a suffix)

Stage results are cached in work/cache by content hash (src/pipeline.py): rerunning a config, or
running a config that shares stages with an earlier one, only computes what changed, and a result
computed from different weights, settings, code or library versions is never reused.
The manifest records the resolved config, the cache keys of every stage and the library versions.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "infer.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--name", default=None, help="output name under submissions/ (default: config name)")
    args = ap.parse_args()
    from common import MODS, sub_key, test_names
    from pipeline import load_config, run
    cfg = load_config(args.config, args.set)
    name = args.name or cfg["name"] + ("_" + hashlib.sha256("|".join(args.set).encode()).hexdigest()[:6]
                                       if args.set else "")
    out_dir = os.path.join(ROOT, "submissions")
    os.makedirs(out_dir, exist_ok=True)
    sub, manifest = run(cfg)
    path = os.path.join(out_dir, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    with open(os.path.join(out_dir, name + ".manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(manifest, config_file=os.path.relpath(args.config, ROOT), overrides=args.set), f,
                  ensure_ascii=False, indent=1)
    # official format check (the organisers' test_images.csv was not in the download: rebuild it)
    csv_path = os.path.join(ROOT, "work", "test_images.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("filename\n" + "".join(sub_key("test", m, n) + "\n" for n in test_names() for m in MODS))
    subprocess.run([sys.executable, os.path.join(ROOT, "9_16_train_set", "make_submission.py"), "--check", path,
                    "--test-images", csv_path], check=True,
                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))  # it prints ✓, which cp950 cannot encode
    c = manifest["counts"]
    print("{} | crack {} | hotspot palette {} gray {} | {} objects | {:.1f} min".format(
        os.path.relpath(path, ROOT), c["crack"], c["hotspot_palette"], c["hotspot_gray"], c["objects"],
        manifest["minutes"]))


if __name__ == "__main__":
    main()
