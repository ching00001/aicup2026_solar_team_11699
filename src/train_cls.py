# -*- coding: utf-8 -*-
"""Per-panel normal/anomaly classifier (EO: crack, IR: hotspot).

    python train_cls.py --mod EO
    python train_cls.py --mod IR

Anomalies are <2% of panels, so each epoch draws a weighted sample with ~25%
anomalies. Model selection by val average precision.
"""
import argparse
import csv
import math
import os

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from common import ROOT, WORK

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# bf16 autocast where supported; fp16 + GradScaler otherwise (e.g. Colab T4)
AMP = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
       and not os.environ.get("AICUP_FP16") else torch.float16)  # AICUP_FP16=1 forces fp16 (T4 test)


class Rot90:
    def __call__(self, x):
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def build_tf(mod, train, size, mean=MEAN, std=STD):
    if not train:
        return T.Compose([T.ToImage(), T.Resize((size, size), antialias=True),
                          T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])
    jitter = T.ColorJitter(0.3, 0.3, 0.2, 0.02) if mod == "EO" else T.ColorJitter(0.35, 0.35)
    return T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([jitter], p=0.8),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        T.ToDtype(torch.float32, scale=True),
        Rot90(),
        T.Normalize(mean, std),
    ])


_LUT = None


def colorize(img):
    """Gray IR (uint8 HxWx3, channels equal; palette images already mapped back to gray by
    ir_palette.normalize_ir) -> the fitted ironbow palette (work/ironbow_lut.npy), i.e. palette-native
    input: gray training crops look like the palette test images, which come back almost unchanged."""
    global _LUT
    if _LUT is None:
        from ir_palette import load_lut
        _LUT = np.clip(np.round(load_lut()), 0, 255).astype(np.uint8)
    return _LUT[np.asarray(img)[..., 0]]


def stretch_contrast(img, rng, target=(60.0, 120.0)):
    """Palette-like contrast for a gray IR crop: palette panels mapped back to gray have an interquartile
    range of about 107 grey levels, gray panels 36-41 (文獻回顧.md §3.1). Stretch the non-black pixels
    about their median so their IQR becomes a random value in `target` (never compress, at most 4x: the
    palette contrast is 2-3x the gray one), clip to 0..255."""
    a = np.asarray(img).astype(np.float32)
    g = a[..., 0]
    m = g > 8
    if m.sum() < 16:
        return img
    q1, med, q3 = np.percentile(g[m], [25, 50, 75])
    k = min(rng.uniform(*target) / max(q3 - q1, 1.0), 4.0)
    if k <= 1.0:
        return img
    out = np.where(m[..., None], np.clip((a - med) * k + med, 0, 255), a)
    return Image.fromarray(out.astype(np.uint8))


class CropDS(Dataset):
    def __init__(self, rows, tf, root="crops", color=False, contrast=0.0):
        self.rows, self.tf, self.root, self.color, self.contrast = rows, tf, root, color, contrast
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        # index files written on Windows hold backslashes; "/" works on both
        img = Image.open(os.path.join(WORK, self.root, r["path"].replace("\\", "/"))).convert("RGB")
        if self.contrast and self.rng.random() < self.contrast:
            img = stretch_contrast(img, self.rng)
        if self.color:
            img = Image.fromarray(colorize(img))
        return self.tf(img), torch.tensor(float(r["label"]))


UNIP_CKPT = os.path.join(WORK, "pretrained", "unip", "unip_vit_base_ibot.safetensors")


def make_unip(pretrained, size):
    """UNIP-B (ICLR 2025, infrared pre-training distilled from iBOT-L; HF casiatao/UNIP, Apache-2.0 weights).
    Plain ViT-B/16; the CLS token was not a distillation target, so classify from mean-pooled patch tokens."""
    size = size or 224
    m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=1, img_size=size, global_pool="avg")
    m.pretrained_cfg = dict(m.pretrained_cfg, mean=MEAN, std=STD)  # iBOT/UNIP use ImageNet statistics
    if pretrained:
        from safetensors.torch import load_file
        from timm.layers import resample_abs_pos_embed
        sd = load_file(UNIP_CKPT)
        sd = {("fc_norm." + k[5:] if k.startswith("norm.") else k): v for k, v in sd.items()}
        g = size // 16
        if sd["pos_embed"].shape[1] != 1 + g * g:
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (g, g), num_prefix_tokens=1)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print("UNIP weights loaded | missing:", missing, "| unexpected:", unexpected)
    return m


MIL_R = 4.0  # log-sum-exp sharpness: between the mean (0) and the max (inf) of the patch logits


class MILViT(nn.Module):
    """ViT with a multiple-instance head (文獻回顧.md §3 #4): one logit per patch token plus a learned
    bias per patch position (the crop margin shows the neighbouring panels), pooled with log-sum-exp,
    so a hot spot covering one to three patches can carry the panel. Arch name: <timm ViT>+mil."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit
        self.patch_bias = nn.Parameter(torch.zeros(vit.patch_embed.num_patches))
        self.pretrained_cfg = vit.pretrained_cfg  # norm_stats() reads it

    @property
    def blocks(self):  # set_drop_path() reaches the ViT blocks through this
        return self.vit.blocks

    def forward(self, x):
        t = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        z = self.vit.head(t).squeeze(-1).float() + self.patch_bias
        return ((torch.logsumexp(MIL_R * z, 1) - math.log(z.shape[1])) / MIL_R)[:, None]


def make_model(arch, pretrained=True, size=None):
    if arch == "unip_vit_base":
        return make_unip(pretrained, size)
    if arch.endswith("+mil"):
        return MILViT(make_model(arch[:-len("+mil")], pretrained, size))
    # ViT-style backbones (DINOv2, EVA02) need the input size to resize their position embeddings
    kw = {"img_size": size} if size and ("vit" in arch or "eva" in arch) else {}
    return timm.create_model(arch, pretrained=pretrained, num_classes=1, **kw)


def norm_stats(model):
    cfg = timm.data.resolve_data_config({}, model=model)
    return tuple(cfg["mean"]), tuple(cfg["std"])


def set_drop_path(model, rate):
    """Stochastic depth while training (Noisy Student's model noise): the rate grows linearly over the
    ViT blocks, like timm's drop_path_rate. It has no parameters and is off in eval mode, so the
    checkpoint and load_cls are unchanged."""
    from timm.layers import DropPath
    blocks = getattr(model, "blocks", None)
    if blocks is None or not hasattr(blocks[0], "drop_path1"):
        raise ValueError("--drop_path needs a timm ViT")
    for i, b in enumerate(blocks):
        r = rate * i / max(len(blocks) - 1, 1)
        b.drop_path1 = DropPath(r) if r > 0 else nn.Identity()
        b.drop_path2 = DropPath(r) if r > 0 else nn.Identity()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=AMP):
            logit = model(x.to(device, non_blocking=True)).float().squeeze(1)
        # 4-way flip TTA
        ps.append(torch.sigmoid(logit).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["EO", "IR"])
    ap.add_argument("--arch", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-epoch", type=int, default=8000)
    ap.add_argument("--pos-frac", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra_index", nargs="+", default=[],
                    help="extra training rows (e.g. crops/pseudo_index.csv), paths relative to the crop root")
    ap.add_argument("--ir_norm", action="store_true", help="IR: 3-channel multi-normalization crops (ir_norm.py)")
    ap.add_argument("--root", default=None, help="crop folder under work/ (default crops, or crops_irnorm with --ir_norm)")
    ap.add_argument("--pad", type=float, default=0.2, help="crop padding the root was cut with; stored in the checkpoint for inference")
    ap.add_argument("--tag", default="", help="suffix for the saved checkpoint, e.g. dinov2")
    ap.add_argument("--full", action="store_true", help="train on train+val (no model selection, last epoch)")
    ap.add_argument("--save_every", action="store_true", help="also save every epoch as <checkpoint stem>.epNN.pt")
    ap.add_argument("--holdout_groups", nargs="+", default=[],
                    help="leave-flight-out: validate on these official train groups, train on the others, save the last epoch")
    ap.add_argument("--groups_csv", default=os.path.join(ROOT, "SolarDefectDataset_supplement", "SolarDefectDataset_supplement",
                                                         "train_groups.csv"), help="official train groups (frame_id, group)")
    ap.add_argument("--drop_pos_groups", nargs="+", default=[],
                    help="drop the anomaly crops of these official train groups and keep their normal panels, e.g. "
                         "G03 G04 for a latent-crack-only hotspot teacher (G02 + G01 positives; 解決方案.md 11/18)")
    ap.add_argument("--drop_path", type=float, default=0.0, help="stochastic depth of the last ViT block while training")
    ap.add_argument("--colorize", action="store_true", help="IR: palette-native input (gray crops mapped through the ironbow LUT)")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="gradient checkpointing (ViT-L at batch 32 fits 16 GB; identical updates, slower)")
    ap.add_argument("--contrast_aug", type=float, default=0.0,
                    help="IR: probability of stretching a training crop to palette-like contrast (stretch_contrast)")
    ap.add_argument("--lp_epochs", type=int, default=0,
                    help="LP-FT: epochs of training only the head on the frozen backbone before full fine-tuning")
    ap.add_argument("--lp_lr", type=float, default=1e-3, help="learning rate of the head-only (linear probe) epochs")
    ap.add_argument("--init", default="", help="backbone weights to start from instead of the pretrained ones "
                                                 "(src/ssl_dino.py output, same arch and size); the head stays new")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root = args.root or ("crops_irnorm" if args.ir_norm else "crops")
    with open(os.path.join(WORK, root, "index.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mod"] == args.mod]
    if args.holdout_groups or args.drop_pos_groups:
        with open(args.groups_csv, encoding="utf-8-sig") as f:
            group = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    if args.holdout_groups:  # whole flights out instead of splits.json (which shares 7 flights between train and val)
        for r in rows:
            r["split"] = "val" if group[r["name"]] in args.holdout_groups else "train"
    if args.drop_pos_groups:
        n = len(rows)
        rows = [r for r in rows if not (float(r["label"]) >= 0.5 and group[r["name"]] in args.drop_pos_groups)]
        print("dropped {} anomaly crops of {}".format(n - len(rows), " ".join(args.drop_pos_groups)))
    tr = [r for r in rows if r["split"] == "train" or args.full]
    va = [r for r in rows if r["split"] == "val"]
    if args.extra_index:
        extra = []
        for path in args.extra_index:
            with open(os.path.join(WORK, path), encoding="utf-8") as f:
                extra += [r for r in csv.DictReader(f) if r["mod"] == args.mod]
        lab = [float(r["label"]) for r in extra]  # pseudo labels may be soft (the teacher's score)
        print("extra training rows: {} (pos {}, soft {})".format(
            len(extra), sum(v >= 0.5 for v in lab), sum(0 < v < 1 for v in lab)))
        tr = tr + extra
    y = np.array([float(r["label"]) >= 0.5 for r in tr])  # sampling counts soft labels >= 0.5 as positives
    w = np.where(y == 1, args.pos_frac / y.sum(), (1 - args.pos_frac) / (y == 0).sum())
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), args.per_epoch, replacement=True)
    device = "cuda"
    model = make_model(args.arch, size=args.size).to(device).to(memory_format=torch.channels_last)
    if args.init:
        ck = torch.load(os.path.join(ROOT, args.init) if not os.path.isabs(args.init) else args.init,
                        map_location="cpu", weights_only=False)
        assert (ck["arch"], ck["size"]) == (args.arch, args.size), (ck["arch"], ck["size"])
        missing, unexpected = model.load_state_dict(ck["state"], strict=False)
        assert not unexpected and all(k.startswith("head") for k in missing), (missing, unexpected)
        print("backbone from", args.init, "| new:", missing)
    if args.drop_path:
        set_drop_path(model, args.drop_path)
    if args.grad_ckpt:
        model.set_grad_checkpointing(True)
    mean, std = norm_stats(model)
    dl_tr = DataLoader(CropDS(tr, build_tf(args.mod, True, args.size, mean, std), root, args.colorize, args.contrast_aug),
                       batch_size=args.batch, sampler=sampler,
                       num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    # validation only logs (with --full the last epoch is saved); large inputs get smaller batches so the
    # pinned host buffers stay small (448 px x 128 crops ran out of host memory on a 16 GB machine)
    va_bs = 128 if args.size <= 256 else max(16, int(128 * (256 / args.size) ** 2))
    dl_va = DataLoader(CropDS(va, build_tf(args.mod, False, args.size, mean, std), root, args.colorize), batch_size=va_bs,
                       num_workers=args.workers, pin_memory=True)
    print("train {} (pos {}) | val {} (pos {})".format(len(tr), y.sum(), len(va), sum(float(r["label"]) >= 0.5 for r in va)))

    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)  # no-op under bf16
    if args.lp_epochs:
        # LP-FT (Kumar et al., ICLR 2022, arXiv 2202.10054): a random head trained jointly with the backbone
        # distorts the pretrained features and hurts out-of-distribution accuracy; fit the head first
        head = model.get_classifier()
        head_ids = {id(p) for p in head.parameters()}
        for p in model.parameters():
            p.requires_grad_(id(p) in head_ids)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lp_lr, weight_decay=0.05)
        model.train()
        for ep in range(args.lp_epochs):
            tot = 0.0
            for x, t in dl_tr:
                x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                t = t.to(device)
                with torch.autocast("cuda", dtype=AMP):
                    loss = crit(model(x).float().squeeze(1), t * 0.95 + 0.025)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item()
            print("lp {:2d} loss {:.4f} (head only)".format(ep, tot / len(dl_tr)), flush=True)
        for p in model.parameters():
            p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    out = os.path.join(WORK, "cls_{}{}{}.pt".format(args.mod, "_" + args.tag if args.tag else "", "_full" if args.full else ""))
    best = -1
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, t in dl_tr:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            t = t.to(device)
            with torch.autocast("cuda", dtype=AMP):
                loss = crit(model(x).float().squeeze(1), t * 0.95 + 0.025)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        p, yv = predict(model, dl_va, device)
        ap_, auc = average_precision_score(yv, p), roc_auc_score(yv, p)
        # best F1 over thresholds
        f1s = [(2 * ((p >= th) & (yv == 1)).sum() / ((p >= th).sum() + (yv == 1).sum() + 1e-9), th)
               for th in np.linspace(0.05, 0.95, 19)]
        bf1, bth = max(f1s)
        f05 = 2 * ((p >= 0.5) & (yv == 1)).sum() / ((p >= 0.5).sum() + (yv == 1).sum() + 1e-9)  # the production threshold
        print("ep {:2d} loss {:.4f} | val AP {:.4f} AUC {:.4f} bestF1 {:.4f}@{:.2f} F1@0.5 {:.4f}".format(
            ep, tot / len(dl_tr), ap_, auc, bf1, bth, f05), flush=True)
        ck = {"arch": args.arch, "size": args.size, "mean": mean, "std": std, "ir_norm": args.ir_norm,
              "pad": args.pad, "drop_path": args.drop_path, "colorize": args.colorize, "lp_epochs": args.lp_epochs, "init": args.init,
              "state": model.state_dict()}
        if args.drop_pos_groups:  # only set for the new option, so existing checkpoints keep their keys
            ck["drop_pos_groups"] = args.drop_pos_groups
        if args.full or args.holdout_groups or ap_ > best:
            best = ap_
            torch.save(ck, out + ".partial")
        if args.save_every:  # every epoch kept as <out stem>.epNN.pt (training-length study)
            torch.save(ck, "{}.ep{:02d}.pt".format(out[:-3], ep + 1))
    # renamed only when training ends: a crashed run leaves <out>.partial, never a finished-looking <out>
    # (run_train.py would skip it as an output made before records existed)
    os.replace(out + ".partial", out)
    print("saved", out, "best AP", best)


if __name__ == "__main__":
    main()
