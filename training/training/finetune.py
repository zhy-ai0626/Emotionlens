"""Few-Shot Personalization: fine-tune the generic model on a target subject.

Backbone-agnostic (works for resnet18, efficientnet_b0/b2, convnext_tiny, vgg16,
and timm:*), uses a stratified split that never cuts through a capture burst, L2-SP regularization against
the generic starting point, webcam augmentation, frozen-BN eval preservation, and
safe calibration temperature clamping.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from dataset import CLASSES, PROJECT_ROOT
from model import build_model
from train import (
    _SplitDataset,
    collect_logits,
    evaluate,
    fit_temperature,
    make_transforms,
    print_confusion,
)

for _cand in (PROJECT_ROOT.parent, PROJECT_ROOT):
    if (_cand / "shared").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from shared.models import freeze_backbone_keep_top, set_frozen_bn_eval  # noqa: E402


# Frames of one key press are at most this far apart; the timestamps of the first
# 1203 photos are whole seconds, so 2 here can be just under 3 in reality.
BURST_GAP_SECONDS = 2.0


def burst_ids(df: pd.DataFrame) -> pd.Series:
    """Number the capture bursts: groups of near-identical frames.

    A new burst starts with another session folder, another instructed emotion
    (capture_label, not the reviewed label: reviewers may label frames of one
    burst differently) or a pause of more than BURST_GAP_SECONDS. Frames with the
    same burst_id (capture.py writes one per key press or clip) always stay
    together; another burst_id alone is not enough, because two quick presses for
    the same emotion look alike too. Rows without a timestamp fall back to
    consecutive frame numbers.
    """
    path = df["filepath"].astype(str).str.replace("\\", "/", regex=False).str.rsplit("/", n=1)
    info = df.reindex(columns=["burst_id", "capture_label", "timestamp"])
    label = info["capture_label"] if "capture_label" in df.columns else df["final_label"]
    order = pd.DataFrame({
        "folder": path.str[0],
        "n": path.str[-1].str.extract(r"(\d+)")[0].astype(float),
        "id": info["burst_id"].fillna("").astype(str),
        "label": label.fillna("").astype(str),
        "t": pd.to_datetime(info["timestamp"], format="ISO8601"),
    }, index=df.index).sort_values(["folder", "n"])
    prev = order.shift()
    pause = (order["t"] - prev["t"]).dt.total_seconds()
    same_id = (order["id"] != "") & (order["id"] == prev["id"])
    # NaN pause = no timestamp on one of the two rows
    apart = (pause.abs() > BURST_GAP_SECONDS).where(
        pause.notna(), (order["n"] - prev["n"] != 1) | (order["id"] != prev["id"].fillna("")))
    new = (order["folder"] != prev["folder"]) | (~same_id & ((order["label"] != prev["label"]) | apart))
    return new.cumsum().reindex(df.index)


def _stratified_split(df: pd.DataFrame, eval_frac: float, seed: int):
    """Hold out ~eval_frac of every class, in whole bursts. A burst with several
    labels counts for its most common one, so it cannot end up on both sides."""
    rng = np.random.default_rng(seed)
    bursts = burst_ids(df)
    main_label = bursts.map(df["final_label"].groupby(bursts).agg(lambda s: s.mode().iloc[0]))
    ft_idx, ev_idx = [], []
    for _, grp in df.groupby(main_label):
        groups = bursts.loc[grp.index].unique()
        rng.shuffle(groups)
        target = max(1, int(round(len(grp) * eval_frac)))
        taken = 0
        for g in groups:
            idx = grp.index[bursts.loc[grp.index] == g].tolist()
            fits = taken + len(idx) <= target or taken == 0
            if taken < target and fits and len(groups) > 1:
                ev_idx.extend(idx)
                taken += len(idx)
            else:
                ft_idx.extend(idx)
    return df.loc[ft_idx].reset_index(drop=True), df.loc[ev_idx].reset_index(drop=True)


def generic_saw_target(ckpt: dict, target: str) -> bool | None:
    """Was the person among the training or validation people of the generic
    checkpoint? Then its score on their held-out photos, and the personalized one
    built on it, are too good. None = the checkpoint does not say, or it was
    distilled from teachers that may know the person."""
    split = ckpt.get("self_subjects")
    if split and target in [*split["train"], *split["val"]]:
        return True
    if not split or ckpt.get("teachers"):
        return None
    return False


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
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints")
    ap.add_argument("--target", default="user5")
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--l2sp", type=float, default=0.01,
                    help="L2-SP penalty anchoring trainable params to generic ckpt")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--head-only", action="store_true",
                    help="freeze entire backbone and fine-tune classifier head only")
    ap.add_argument("--webcam-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--face-dir", default=None,
                    help="override face_dir (defaults to ckpt's face_dir)")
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
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    img_size = int(ckpt.get("img_size", 224))
    face_dir = args.face_dir if args.face_dir is not None else ckpt.get("face_dir")
    backbone = ckpt.get("backbone", "resnet18")
    print(f"loaded {args.ckpt}: backbone={backbone}  epoch={ckpt.get('epoch','?')}  "
          f"val_acc(saved)={ckpt.get('val_acc',float('nan')):.3f}  "
          f"img_size={img_size}  face_dir={face_dir}")

    prelabels = PROJECT_ROOT / "prelabels.csv"
    df = pd.read_csv(prelabels)
    df = df[df["reviewed"].astype(str).str.lower() == "true"]
    df = df[df["final_label"].isin(CLASSES)]
    demo_mode = args.target == "all"
    saw_target = generic_saw_target(ckpt, args.target)
    if not demo_mode and saw_target is not False:
        print(f"NOTE: {args.ckpt} {'was trained or selected' if saw_target else 'may have been trained'} with "
              f"photos of {args.target}, so the scores below do not show how well this works for a new "
              f"person. For that, start from their LOSO fold: --ckpt .../loso/fold_{args.target}/best.pt")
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
        ft_df = df.reset_index(drop=True)
        ev_df = None
        print(f"  ft_train  n={len(ft_df)}  (demo deployment ckpt; no held-out)")
    else:
        ft_df, ev_df = _stratified_split(df, args.eval_frac, args.seed)
        print(f"  ft_train  n={len(ft_df)}  ({dict(ft_df['final_label'].value_counts())})")
        print(f"  ft_eval   n={len(ev_df)}  ({dict(ev_df['final_label'].value_counts())})")

    train_tf, eval_tf = make_transforms(img_size, webcam_aug=args.webcam_aug)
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

    model = build_model(num_classes=len(CLASSES), pretrained=False,
                        backbone=backbone, img_size=img_size).to(device)
    model.load_state_dict(ckpt["model_state"])

    if ev_loader is not None:
        print("\n=== Generic (best.pt) on ft_eval ===")
        generic = evaluate(model, ev_loader, device, tta=False)["overall"]
        print(f"  acc={generic['acc']:.3f}  loss={generic['loss']:.3f}  n={generic['n']}")
        print_confusion(generic["conf"], title="generic ft_eval")
    else:
        generic = None

    trainable, total = freeze_backbone_keep_top(
        model, backbone, unfreeze_last_stage=not args.head_only
    )
    print(f"\nbackbone={backbone} head_only={args.head_only}. "
          f"trainable params = {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    init_params = [p.detach().clone() for p in trainable_params]

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model.train()
        set_frozen_bn_eval(model)
        loss_sum = correct = total_n = 0
        for imgs, labels, _soft, _src in ft_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            if args.l2sp > 0:
                sp = sum((p - p0).pow(2).sum() for p, p0 in zip(trainable_params, init_params))
                loss = loss + args.l2sp * sp
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total_n += imgs.size(0)
        print(f"  ft epoch {epoch}/{args.epochs}  "
              f"loss={loss_sum/total_n:.3f}  acc={correct/total_n:.3f}")

    base_calib = dict(ckpt.get("calibration") or {"temperature": 1.0, "bias": [0.0] * len(CLASSES)})
    if ev_loader is not None:
        print("\n=== Personalized on ft_eval ===")
        personalized = evaluate(model, ev_loader, device, tta=False)["overall"]
        print(f"  acc={personalized['acc']:.3f}  loss={personalized['loss']:.3f}  "
              f"n={personalized['n']}")
        print_confusion(personalized["conf"], title="personalized ft_eval")

        delta = personalized["acc"] - generic["acc"]
        print("\n=== Generic vs Personalized on ft_eval ===")
        print(f"  generic       acc = {generic['acc']:.3f}")
        print(f"  personalized  acc = {personalized['acc']:.3f}")
        print(f"  delta             = {delta:+.3f}")

        if len(ev_df) >= 20:
            vl, vy, _ = collect_logits(model, ev_loader, device)
            b = torch.tensor(base_calib.get("bias", [0.0] * len(CLASSES)), dtype=torch.float32)
            T = float(np.clip(fit_temperature(vl + b, vy), 0.7, 3.0))
            base_calib["temperature"] = round(T, 4)
        else:
            base_calib["temperature"] = max(1.0, float(base_calib.get("temperature", 1.0)))
    else:
        personalized = None
        base_calib["temperature"] = max(1.0, float(base_calib.get("temperature", 1.0)))

    args.out.mkdir(parents=True, exist_ok=True)
    out_name = "demo_personalized.pt" if demo_mode else "personalized.pt"
    out_pt = args.out / out_name
    save_dict = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "classes": CLASSES,
        "img_size": img_size,
        "face_dir": face_dir,
        "crop_rule": ckpt.get("crop_rule"),
        "backbone": backbone,
        "calibration": base_calib,
        "lr": args.lr,
        "target_subject": args.target,
        "ft_epochs": args.epochs,
    }
    if not demo_mode:
        save_dict["generic_acc"] = float(generic["acc"])
        save_dict["personalized_acc"] = float(personalized["acc"])
        save_dict["generic_saw_target"] = saw_target
        save_dict["ft_eval_files"] = ev_df["filepath"].tolist()
    torch.save(save_dict, out_pt)
    print(f"\nsaved: {out_pt}")

    if demo_mode:
        return

    report = {
        "target": args.target,
        "backbone": backbone,
        "generic_saw_target": saw_target,
        "ft_train_n": int(len(ft_df)),
        "ft_eval_n": int(len(ev_df)),
        "ft_eval_bursts": int(burst_ids(ev_df).nunique()),
        "ft_epochs": args.epochs,
        "lr": args.lr,
        "calibration": base_calib,
        "generic": {"acc": float(generic["acc"]), "loss": float(generic["loss"]),
                    "macro_f1": float(generic["macro_f1"]),
                    "confusion_matrix": generic["conf"].tolist()},
        "personalized": {"acc": float(personalized["acc"]),
                         "loss": float(personalized["loss"]),
                         "macro_f1": float(personalized["macro_f1"]),
                         "confusion_matrix": personalized["conf"].tolist()},
        "classes": CLASSES,
    }
    out_json = args.out / "personalized_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved: {out_json}")


if __name__ == "__main__":
    main()
