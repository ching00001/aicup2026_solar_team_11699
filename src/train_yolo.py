# -*- coding: utf-8 -*-
"""Train the single-class panel segmenter.

    python train_yolo.py --mod EO --imgsz 1280 --batch 8
    python train_yolo.py --mod IR --imgsz 960 --batch 16
"""
import argparse
import os

from ultralytics import YOLO

from common import WORK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["EO", "IR"])
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    ap.add_argument("--full", action="store_true", help="train on train+val (val split is then only a sanity check)")
    ap.add_argument("--data", default=None, help="another dataset yaml (overrides --full), e.g. a hold-out experiment")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data or os.path.join(WORK, "yolo_" + args.mod, "data_full.yaml" if args.full else "data.yaml"),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        workers=args.workers,
        project=os.path.join(WORK, "runs"),
        name=args.name or "seg_" + args.mod,
        exist_ok=True,
        cos_lr=True,
        close_mosaic=10,
        max_det=500,
        # panels are rigid rectangles seen roughly top-down: allow rotation/flip, mild color jitter
        degrees=10.0,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.0 if args.mod == "IR" else 0.015,
        hsv_s=0.0 if args.mod == "IR" else 0.5,
        hsv_v=0.4,
        scale=0.5,
        mosaic=1.0,
        plots=True,
        seed=0,
    )


if __name__ == "__main__":
    main()
