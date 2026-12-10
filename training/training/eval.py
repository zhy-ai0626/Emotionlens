"""Standalone evaluator: load a checkpoint, print confusion matrices.

Run this while training is still going to peek at the current best.pt
without interrupting training. Or run after training to re-inspect.

Usage:
    python eval.py                                # default: val+test from dataset/
    python eval.py --self-only                    # from prelabels.csv split
    python eval.py --splits val                   # only val
    python eval.py --ckpt checkpoints/best.pt     # explicit ckpt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import CLASSES, EmotionDataset, PROJECT_ROOT
from model import build_model
from train import (evaluate, print_confusion, make_transforms,
                   split_self_only, _SplitDataset)


def _pick_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints" / "best.pt")
    ap.add_argument("--data-dir", type=Path,
                    default=PROJECT_ROOT / "dataset",
                    help="dir containing train.csv/val.csv/test.csv")
    ap.add_argument("--self-only", action="store_true",
                    help="evaluate against prelabels.csv split instead of dataset/")
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    choices=["train", "val", "test"],
                    help="which splits to evaluate")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tta", action="store_true",
                    help="test-time aug: average over h-flip")
    ap.add_argument("--face-crop", action="store_true",
                    help="use raw_face/ instead of raw/")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = _pick_device(args.device)
    print(f"device: {device}")

    if not args.ckpt.exists():
        raise FileNotFoundError(f"{args.ckpt} not found")
    ckpt = torch.load(args.ckpt, map_location=device)
    img_size = int(ckpt.get("img_size", 224))
    _, eval_tf = make_transforms(img_size)

    # Old ckpts (pre-backbone-flag) don't have "backbone" key → default to resnet18
    # so we stay backwards compatible with the original final_outputs/best.pt.
    backbone = ckpt.get("backbone", "resnet18")
    model = build_model(num_classes=len(CLASSES), pretrained=False,
                        backbone=backbone).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    val_acc_saved = ckpt.get("val_acc", float("nan"))
    print(f"checkpoint: epoch={ckpt.get('epoch','?')}  "
          f"val_acc(saved)={val_acc_saved:.3f}  "
          f"img_size={img_size}  backbone={backbone}")

    face_dir = "raw_face" if args.face_crop else None
    if args.self_only:
        df = split_self_only(PROJECT_ROOT / "prelabels.csv", seed=args.seed)
        datasets = {s: _SplitDataset(df[df.split == s], eval_tf, face_dir=face_dir)
                    for s in ["train", "val", "test"]}
    else:
        for split in args.splits:
            p = args.data_dir / f"{split}.csv"
            if not p.exists():
                raise FileNotFoundError(
                    f"{p} not found. Add --self-only or run merge_ferplus.py."
                )
        datasets = {s: EmotionDataset(args.data_dir / f"{s}.csv", eval_tf,
                                       face_dir=face_dir)
                    for s in args.splits}

    pin = device.type == "cuda"
    for split in args.splits:
        ds = datasets[split]
        if len(ds) == 0:
            print(f"\n[{split}] empty — skipping")
            continue
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)
        res = evaluate(model, loader, device, tta=args.tta)
        print(f"\n=== {split.upper()} (n={len(ds)}) ===")
        for k, v in res.items():
            print(f"[{k}] n={v['n']}  loss={v['loss']:.3f}  acc={v['acc']:.3f}")
        for k, v in res.items():
            print()
            print_confusion(v["conf"], title=f"{split} {k} confusion")


if __name__ == "__main__":
    main()
