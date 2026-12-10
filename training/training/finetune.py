"""Few-Shot Personalization: fine-tune the generic model on a target subject.

Loads checkpoints/best.pt (the generic model trained on FERPlus + RAF-DB +
self-captured data), fine-tunes a small head on K samples of one user, and
writes personalized.pt + a Generic-vs-Personalized comparison report.

Protocol (Few-Shot Personalization section of the report):
  1. Load checkpoints/best.pt (generic model)
  2. Take all reviewed frames of the target subject
     (default user5, the held-out test subject)
  3. 80/20 class-stratified split BY BURST: capture.py saves several
     near-identical frames per key press, so frames are grouped into bursts
     (same session, same label, consecutive file numbers) and a whole burst
     goes to one side. A per-frame split leaked near-duplicates into ft_eval.
  4. Freeze ResNet-18 conv1 / bn1 / layer1 / layer2 / layer3;
     only layer4 + fc remain trainable. Frozen BatchNorm layers are kept in
     eval mode so their running statistics do not drift towards one person.
  5. 5 epochs, lr=1e-5 by default (see report Sec 5.5 for the lr ablation
     that motivates lr=1e-4 as the production choice)
  6. Compare generic vs personalized accuracy + confusion matrix on ft_eval

Outputs:
  checkpoints/personalized.pt           deployable per-user checkpoint
  checkpoints/personalized_report.json  Generic vs Personalized table for the report

Usage:
    python finetune.py                    # default target=user5, epochs=5, lr=1e-5
    python finetune.py --target user1     # change target subject
    python finetune.py --epochs 10 --lr 5e-6
    python finetune.py --target all       # demo-deployment checkpoint:
                                          # fine-tune on ALL 6 users together,
                                          # skip eval split, write
                                          # demo_personalized.pt only
                                          # (NOT used in any reported evaluation)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from dataset import CLASSES, PROJECT_ROOT
from model import build_model
from train import _SplitDataset, evaluate, make_transforms, print_confusion


FREEZE_PREFIXES = ("conv1", "bn1", "layer1", "layer2", "layer3")


def burst_ids(df: pd.DataFrame) -> pd.Series:
    """Group frames into capture bursts: same session folder, same label,
    consecutive frame numbers (e.g. 0004/0005/0006)."""
    parts = df["filepath"].str.replace("\\", "/", regex=False).str.split("/")
    session = parts.str[-2]
    frame_no = parts.str[-1].str.extract(r"(\d+)")[0].astype(float)
    order = pd.DataFrame({"s": session, "n": frame_no, "y": df["final_label"]},
                         index=df.index).sort_values(["s", "n"])
    new = (order["s"] != order["s"].shift()) | (order["y"] != order["y"].shift()) \
        | (order["n"] - order["n"].shift() != 1)
    return new.cumsum().reindex(df.index)


def _stratified_split(df: pd.DataFrame, eval_frac: float, seed: int):
    """Per class, hold out ~eval_frac of the frames, taking whole bursts."""
    rng = np.random.default_rng(seed)
    bursts = burst_ids(df)
    ft_idx, ev_idx = [], []
    for _, grp in df.groupby("final_label"):
        groups = bursts.loc[grp.index].unique()
        rng.shuffle(groups)
        target = max(1, int(round(len(grp) * eval_frac)))
        taken = 0
        for g in groups:
            idx = grp.index[bursts.loc[grp.index] == g].tolist()
            fits = taken + len(idx) <= target or taken == 0
            if taken < target and fits and len(groups) > 1:
                ev_idx.extend(idx); taken += len(idx)
            else:
                ft_idx.extend(idx)
    return df.loc[ft_idx].reset_index(drop=True), df.loc[ev_idx].reset_index(drop=True)


def _freeze_bn_eval(model: nn.Module) -> None:
    """Put BatchNorm layers inside frozen blocks into eval mode."""
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and \
                any(name.startswith(pre) for pre in FREEZE_PREFIXES):
            m.eval()


def _pick_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _freeze(model: nn.Module) -> tuple[int, int]:
    total = trainable = 0
    for name, p in model.named_parameters():
        total += p.numel()
        if any(name.startswith(pre) for pre in FREEZE_PREFIXES):
            p.requires_grad_(False)
        else:
            trainable += p.numel()
    return trainable, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints" / "best.pt")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints")
    ap.add_argument("--target", default="user5",
                    help="target subject (default user5, the held-out test "
                         "subject; pass 'all' to enter demo-deployment mode)")
    ap.add_argument("--eval-frac", type=float, default=0.2,
                    help="fraction of target subject held out for eval, "
                         "class-stratified (default 0.2)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _pick_device(args.device)
    print(f"device: {device}")

    if not args.ckpt.exists():
        raise FileNotFoundError(
            f"{args.ckpt} not found - run train.py first to produce best.pt")
    ckpt = torch.load(args.ckpt, map_location=device)
    img_size = int(ckpt.get("img_size", 224))
    face_dir = ckpt.get("face_dir")
    print(f"loaded {args.ckpt}: epoch={ckpt.get('epoch','?')}  "
          f"val_acc(saved)={ckpt.get('val_acc',float('nan')):.3f}  "
          f"img_size={img_size}  face_dir={face_dir}")

    prelabels = PROJECT_ROOT / "prelabels.csv"
    df = pd.read_csv(prelabels)
    df = df[df["reviewed"].astype(str).str.lower() == "true"]
    df = df[df["final_label"].isin(CLASSES)]
    demo_mode = args.target == "all"
    if not demo_mode:
        df = df[df["subject"] == args.target].copy()
        if df.empty:
            raise SystemExit(
                f"prelabels.csv has no reviewed rows with subject={args.target}")
    else:
        df = df.copy()
    df["filepath"] = df["filepath"].astype(str).str.replace("\\", "/", regex=False)
    print(f"\ntarget={args.target}  n={len(df)}")
    print(f"  class dist: {df['final_label'].value_counts().to_dict()}")
    if demo_mode:
        print(f"  subject dist: {df['subject'].value_counts().to_dict()}")

    if demo_mode:
        ft_df = df.reset_index(drop=True)
        ev_df = None
        print(f"  ft_train  n={len(ft_df)}  (demo deployment ckpt; no held-out)")
    else:
        ft_df, ev_df = _stratified_split(df, args.eval_frac, args.seed)
        print(f"  ft_train  n={len(ft_df)}  ({dict(ft_df['final_label'].value_counts())})")
        print(f"  ft_eval   n={len(ev_df)}  ({dict(ev_df['final_label'].value_counts())})")

    train_tf, eval_tf = make_transforms(img_size)
    ft_ds = _SplitDataset(ft_df, train_tf, face_dir=face_dir)
    pin = device.type == "cuda"
    ft_loader = DataLoader(ft_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers, pin_memory=pin, drop_last=False)
    if ev_df is not None:
        ev_ds = _SplitDataset(ev_df, eval_tf, face_dir=face_dir)
        ev_loader = DataLoader(ev_ds, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=pin)
    else:
        ev_loader = None

    # Old ckpts default to resnet18; new VGG16 ckpts carry "backbone" key.
    backbone = ckpt.get("backbone", "resnet18")
    model = build_model(num_classes=len(CLASSES), pretrained=False,
                        backbone=backbone).to(device)
    model.load_state_dict(ckpt["model_state"])

    if ev_loader is not None:
        print("\n=== Generic (best.pt) on ft_eval ===")
        generic = evaluate(model, ev_loader, device, tta=False)["overall"]
        print(f"  acc={generic['acc']:.3f}  loss={generic['loss']:.3f}  n={generic['n']}")
        print_confusion(generic["conf"], title="generic ft_eval")
    else:
        generic = None

    trainable, total = _freeze(model)
    print(f"\nfrozen up to layer3.  trainable params = {trainable:,} / {total:,} "
          f"({100*trainable/total:.1f}%)")

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model.train()
        _freeze_bn_eval(model)
        loss_sum = correct = total_n = 0
        for imgs, labels, _src in ft_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total_n += imgs.size(0)
        print(f"  ft epoch {epoch}/{args.epochs}  "
              f"loss={loss_sum/total_n:.3f}  acc={correct/total_n:.3f}")

    if ev_loader is not None:
        print("\n=== Personalized on ft_eval ===")
        personalized = evaluate(model, ev_loader, device, tta=False)["overall"]
        print(f"  acc={personalized['acc']:.3f}  loss={personalized['loss']:.3f}  "
              f"n={personalized['n']}")
        print_confusion(personalized["conf"], title="personalized ft_eval")

        print("\n=== Generic vs Personalized on ft_eval ===")
        delta = personalized["acc"] - generic["acc"]
        print(f"  generic       acc = {generic['acc']:.3f}")
        print(f"  personalized  acc = {personalized['acc']:.3f}")
        print(f"  delta             = {delta:+.3f}")
    else:
        personalized = None

    args.out.mkdir(parents=True, exist_ok=True)
    out_name = "demo_personalized.pt" if demo_mode else "personalized.pt"
    out_pt = args.out / out_name
    save_dict = {
        "model_state": model.state_dict(),
        "classes": CLASSES,
        "img_size": img_size,
        "face_dir": face_dir,
        "crop_rule": ckpt.get("crop_rule"),
        "calibration": ckpt.get("calibration"),
        "lr": args.lr,
        "target_subject": args.target,
        "ft_epochs": args.epochs,
    }
    if not demo_mode:
        save_dict["generic_acc"] = float(generic["acc"])
        save_dict["personalized_acc"] = float(personalized["acc"])
    torch.save(save_dict, out_pt)
    print(f"\nsaved: {out_pt}")

    if demo_mode:
        return

    report = {
        "target": args.target,
        "ft_train_n": int(len(ft_df)),
        "ft_eval_n": int(len(ev_df)),
        "ft_epochs": args.epochs,
        "lr": args.lr,
        "generic": {"acc": float(generic["acc"]), "loss": float(generic["loss"]),
                    "confusion_matrix": generic["conf"].tolist()},
        "personalized": {"acc": float(personalized["acc"]),
                         "loss": float(personalized["loss"]),
                         "confusion_matrix": personalized["conf"].tolist()},
        "classes": CLASSES,
    }
    out_json = args.out / "personalized_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved: {out_json}")


if __name__ == "__main__":
    main()
