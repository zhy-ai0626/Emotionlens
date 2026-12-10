"""Train a 7-class facial emotion classifier (ResNet18 + ImageNet, contempt dropped).

Reads dataset/{train,val,test}.csv (merge_ferplus.py output) by default.
Pass --self-only to skip the merged dataset and train directly on
prelabels.csv with a subject-stratified split.

Quality improvements (all opt-in via flags, defaults are sensible):
  --label-smoothing F     CE label smoothing (default 0.1)
  --self-oversample N     oversample self-source samples N× via
                          WeightedRandomSampler (default 1.0 = off)
  --mixup-alpha F         mixup beta param (default 0.0 = off)
  --face-crop             load images from raw_face/ instead of raw/
                          (run face_crop.py first to populate it)
  --tta                   in the final eval, average over horizontal flip

  --webcam-aug            extra augmentation for the webcam domain: JPEG
                          re-compression, blur, rotation, grayscale
  --class-weights MODE    inv (old default) | sqrt | none
  --select-metric M       acc (old) | macro_f1: mean of public-data macro-F1
                          and self-data macro-F1 on val, so the one held-out
                          person is not drowned out by 5k public images
  --amp                   mixed precision + channels_last on CUDA (default on)

After training, a softmax temperature is fitted on val (NLL) and stored in
best.pt as "calibration"; the app uses it instead of its hand-set values.
best.pt also records "crop_rule" so the app crops faces the same way.

Resuming: --resume continues from <out-dir>/last.pt (written after every
epoch) — point --out-dir at Google Drive so a dropped Colab session loses at
most one epoch.

Early stopping: --patience N (default 8).
Periodic confusion: --print-conf-every N (default 5).

Usage:
    python train.py                                  # FERPlus + self mixed
    python train.py --self-only                      # self only
    python train.py --self-oversample 20             # mixed, oversample self
    python train.py --face-crop --self-oversample 20 --tta  # full pipeline
"""
from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from dataset import CLASSES, SOURCES, SOURCE_TO_IDX, EmotionDataset, PROJECT_ROOT
from face_crop import CROP_RULE
from model import build_model


class RandomJPEG:
    """Re-encode as JPEG at a random quality (webcam frames are JPEGs)."""

    def __init__(self, p: float = 0.4, quality=(30, 90)):
        self.p, self.quality = p, quality

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def make_transforms(img_size: int = 224, webcam_aug: bool = False):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    extra = [
        transforms.RandomRotation(10),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        RandomJPEG(p=0.4),
    ] if webcam_aug else []
    train_tf = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2) if webcam_aug else transforms.ColorJitter(0.2, 0.2, 0.2),
        *extra,
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


# Subject -> split, shared with merge_ferplus.py (single copy in the JSON).
def _load_subject_split() -> dict[str, str]:
    with open(PROJECT_ROOT / "self_subject_split.json", encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


SELF_SUBJECT_SPLIT: dict[str, str] = _load_subject_split()


def split_self_only(prelabels_csv: Path, seed: int = 42):
    _ = seed  # split is driven by the explicit dict above; seed kept for API stability
    df = pd.read_csv(prelabels_csv)
    df = df[df["reviewed"].astype(str).str.lower() == "true"]
    df = df[df["final_label"].isin(CLASSES)]
    df = df.copy()
    df["filepath"] = df["filepath"].str.replace("\\", "/", regex=False)
    unknown = sorted(set(df["subject"].unique()) - SELF_SUBJECT_SPLIT.keys())
    if unknown:
        print(f"WARNING: unregistered subjects {unknown}, defaulting them to train split.")
    df["split"] = df["subject"].map(lambda s: SELF_SUBJECT_SPLIT.get(s, "train"))
    by_split = {sp: sorted(df[df.split == sp]["subject"].unique().tolist())
                for sp in ("train", "val", "test")}
    print(f"self-only split (locked map): train={by_split['train']} "
          f"val={by_split['val']} test={by_split['test']}")
    return df


class _SplitDataset(EmotionDataset):
    """Adapter so a (filepath,final_label) DataFrame works without a disk CSV."""

    def __init__(self, df, transform, face_dir=None):
        df = df[df["final_label"].isin(CLASSES)].copy()
        df["_src_idx"] = SOURCE_TO_IDX["self"]
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.face_dir = face_dir
        self.path_col = "filepath"
        self.label_col = "final_label"
        self.subjects = sorted(self.df["subject"].unique().tolist())
        self.check_face_files()


def class_weights(train_ds: EmotionDataset, device, mode: str = "inv") -> torch.Tensor | None:
    """inv: total/(K*count) (strong; made the old model over-predict disgust),
    sqrt: its square root (milder), none: unweighted."""
    if mode == "none":
        return None
    counts = np.array(train_ds.class_counts(), dtype=np.float64)
    counts[counts == 0] = 1
    w = counts.sum() / (len(counts) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w, dtype=torch.float32, device=device)


def macro_f1(conf) -> float:
    """Macro-F1 over classes that have support, from a confusion matrix."""
    conf = np.asarray(conf, dtype=np.float64)
    f1 = []
    for c in range(conf.shape[0]):
        support = conf[c].sum()
        if support == 0:
            continue
        tp = conf[c, c]
        prec = tp / conf[:, c].sum() if conf[:, c].sum() else 0.0
        rec = tp / support
        f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1)) if f1 else 0.0


def selection_score(res: dict, metric: str) -> float:
    """Number used to pick the best epoch (higher is better)."""
    if metric == "acc":
        return res["overall"]["acc"]
    parts = []
    public = [res[k]["conf"] for k in ("ferplus", "rafdb") if k in res]
    if public:
        parts.append(macro_f1(sum(public)))
    if "self" in res:
        parts.append(macro_f1(res["self"]["conf"]))
    return float(np.mean(parts)) if parts else macro_f1(res["overall"]["conf"])


def build_sampler(train_ds: EmotionDataset, self_oversample: float) -> WeightedRandomSampler | None:
    if self_oversample <= 1.0:
        return None
    src = train_ds.source_indices()
    self_idx = SOURCE_TO_IDX["self"]
    weights = [self_oversample if s == self_idx else 1.0 for s in src]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def mixup(imgs: torch.Tensor, labels: torch.Tensor, alpha: float):
    if alpha <= 0:
        return imgs, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    imgs_mixed = lam * imgs + (1 - lam) * imgs[idx]
    return imgs_mixed, labels, labels[idx], lam


def _to_input(imgs, device, amp):
    imgs = imgs.to(device, non_blocking=True)
    return imgs.to(memory_format=torch.channels_last) if amp else imgs


def train_one_epoch(model, loader, optimizer, criterion, device, desc, mixup_alpha=0.0,
                    amp=False, scaler=None):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels, _src in tqdm(loader, desc=desc, leave=False):
        imgs = _to_input(imgs, device, amp)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            if mixup_alpha > 0:
                imgs_m, y_a, y_b, lam = mixup(imgs, labels, mixup_alpha)
                logits = model(imgs_m)
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                # accuracy on the dominant target only (informational)
                correct += (logits.argmax(1) == (y_a if lam >= 0.5 else y_b)).sum().item()
            else:
                logits = model(imgs)
                loss = criterion(logits, labels)
                correct += (logits.argmax(1) == labels).sum().item()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def collect_logits(model, loader, device, amp=False):
    """(logits float32 [N,7], labels [N], sources [N]) on CPU, no TTA."""
    model.eval()
    out_l, out_y, out_s = [], [], []
    for imgs, labels, sources in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(_to_input(imgs, device, amp))
        out_l.append(logits.float().cpu()); out_y.append(labels); out_s.append(torch.as_tensor(sources))
    return torch.cat(out_l), torch.cat(out_y), torch.cat(out_s)


def fit_temperature(logits, labels) -> float:
    """Single softmax temperature minimising NLL (Guo et al., 2017)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().item())


def ece(probs, labels, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    conf, pred = probs.max(1)
    acc = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - acc[m].mean().item())
    return total


@torch.no_grad()
def evaluate(model, loader, device, tta: bool = False, amp: bool = False) -> dict:
    """Return {bucket: {loss, acc, n, conf}} where bucket ∈ {"overall", *SOURCES}.

    tta=True: average softmax over (image, h-flipped image).
    """
    model.eval()
    nll = nn.CrossEntropyLoss(reduction="none")
    keys = ["overall"] + SOURCES
    acc = {k: {"loss_sum": 0.0, "correct": 0, "total": 0,
               "conf": torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)}
           for k in keys}

    for imgs, labels, sources in loader:
        imgs = _to_input(imgs, device, amp)
        labels = labels.to(device, non_blocking=True)
        if tta:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits1 = model(imgs).float()
                logits2 = model(torch.flip(imgs, dims=[-1])).float()
            probs = 0.5 * (F.softmax(logits1, dim=1) + F.softmax(logits2, dim=1))
            losses = F.nll_loss(torch.log(probs.clamp_min(1e-9)),
                                labels, reduction="none")
            preds = probs.argmax(1)
        else:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(imgs).float()
            losses = nll(logits, labels)
            preds = logits.argmax(1)

        labels_cpu = labels.cpu()
        preds_cpu = preds.cpu()
        losses_cpu = losses.cpu()
        sources_cpu = sources if isinstance(sources, torch.Tensor) else torch.tensor(sources)

        for i in range(imgs.size(0)):
            t, p = int(labels_cpu[i]), int(preds_cpu[i])
            l = float(losses_cpu[i])
            ok = int(t == p)
            src_name = SOURCES[int(sources_cpu[i])]
            for k in ("overall", src_name):
                acc[k]["loss_sum"] += l
                acc[k]["correct"] += ok
                acc[k]["total"] += 1
                acc[k]["conf"][t, p] += 1

    out = {}
    for k, s in acc.items():
        if s["total"] == 0:
            continue
        out[k] = {
            "loss": s["loss_sum"] / s["total"],
            "acc": s["correct"] / s["total"],
            "macro_f1": macro_f1(s["conf"]),
            "n": s["total"],
            "conf": s["conf"],
        }
    return out


def print_confusion(conf: torch.Tensor, title: str = "confusion matrix"):
    print(f"{title} (rows=true, cols=pred):")
    print("         " + " ".join(f"{c[:5]:>6s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        row = " ".join(f"{int(conf[i, j].item()):>6d}" for j in range(len(CLASSES)))
        print(f"{c[:8]:>8s} {row}")


def _print_results(results: dict, split_name: str):
    print(f"\n=== {split_name.upper()} ===")
    for k, v in results.items():
        print(f"[{k}] n={v['n']}  loss={v['loss']:.3f}  acc={v['acc']:.3f}  macroF1={v['macro_f1']:.3f}")
    for k, v in results.items():
        print()
        print_confusion(v["conf"], title=f"{split_name} {k} confusion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset")
    ap.add_argument("--self-only", action="store_true")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=8,
                    help="stop if val_acc hasn't improved for N epochs (0=off)")
    ap.add_argument("--print-conf-every", type=int, default=5,
                    help="print val confusion every N epochs (0=only at end)")
    ap.add_argument("--label-smoothing", type=float, default=0.1,
                    help="label smoothing for CE loss (0=off)")
    ap.add_argument("--self-oversample", type=float, default=1.0,
                    help="oversample self-source samples N× in training "
                         "(default 1=off; try 20 for FERPlus+self mix)")
    ap.add_argument("--mixup-alpha", type=float, default=0.0,
                    help="mixup beta param (0=off, try 0.2-0.4)")
    ap.add_argument("--backbone",
                    choices=["resnet18", "vgg16", "efficientnet_b0"],
                    default="resnet18",
                    help="backbone architecture (default resnet18)")
    ap.add_argument("--face-crop", action="store_true",
                    help="use raw_face/ instead of raw/ (run face_crop.py first)")
    ap.add_argument("--tta", action="store_true",
                    help="test-time aug: avg over h-flip in final eval")
    ap.add_argument("--device", default=None, help="auto: cuda > mps > cpu")
    ap.add_argument("--webcam-aug", action="store_true",
                    help="JPEG/blur/rotation/grayscale augmentation for webcam frames")
    ap.add_argument("--class-weights", choices=["inv", "sqrt", "none"], default="inv")
    ap.add_argument("--select-metric", choices=["acc", "macro_f1"], default="acc")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="mixed precision + channels_last (CUDA only)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out-dir>/last.pt if it exists")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    device = torch.device(args.device)
    amp = bool(args.amp and device.type == "cuda")
    print(f"device: {device}  amp: {amp}")
    print(f"flags: label_smoothing={args.label_smoothing}  "
          f"self_oversample={args.self_oversample}  "
          f"mixup={args.mixup_alpha}  "
          f"face_crop={args.face_crop}  tta={args.tta}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = make_transforms(args.img_size, webcam_aug=args.webcam_aug)
    face_dir = "raw_face" if args.face_crop else None

    if args.self_only:
        prelabels = PROJECT_ROOT / "prelabels.csv"
        if not prelabels.exists():
            raise FileNotFoundError(f"{prelabels} not found")
        df = split_self_only(prelabels, seed=args.seed)
        train_ds = _SplitDataset(df[df.split == "train"], train_tf, face_dir=face_dir)
        val_ds = _SplitDataset(df[df.split == "val"], eval_tf, face_dir=face_dir)
        test_ds = _SplitDataset(df[df.split == "test"], eval_tf, face_dir=face_dir)
    else:
        for split in ["train", "val", "test"]:
            p = args.data_dir / f"{split}.csv"
            if not p.exists():
                raise FileNotFoundError(
                    f"{p} not found. Run `python ../merge_ferplus.py --ferplus-dir ...` "
                    f"first, or use `--self-only`.")
        train_ds = EmotionDataset(args.data_dir / "train.csv", train_tf, face_dir=face_dir)
        val_ds = EmotionDataset(args.data_dir / "val.csv", eval_tf, face_dir=face_dir)
        test_ds = EmotionDataset(args.data_dir / "test.csv", eval_tf, face_dir=face_dir)

    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    print(f"train class counts: {dict(zip(CLASSES, train_ds.class_counts()))}")
    if hasattr(train_ds, "source_counts"):
        print(f"train source counts: {train_ds.source_counts()}")
        print(f"val   source counts: {val_ds.source_counts()}")
        print(f"test  source counts: {test_ds.source_counts()}")

    sampler = build_sampler(train_ds, args.self_oversample)
    if sampler is not None:
        print(f"using WeightedRandomSampler: self ×{args.self_oversample}")

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=(sampler is None), sampler=sampler,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=pin)

    model = build_model(num_classes=len(CLASSES), pretrained=True,
                        backbone=args.backbone).to(device)
    if amp:
        model = model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda") if amp else None
    print(f"backbone: {args.backbone}  "
          f"params: {sum(p.numel() for p in model.parameters()):,}")
    weights = class_weights(train_ds, device, args.class_weights)
    print(f"class weights ({args.class_weights}): "
          f"{None if weights is None else [round(w, 2) for w in weights.tolist()]}")
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = -1.0
    epochs_since_best = 0
    history = []
    stopped_early = False
    last_epoch = 0
    start_epoch = 1
    t0 = time.time()

    last_path = args.out_dir / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(st["model_state"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_epoch, last_epoch = st["epoch"] + 1, st["epoch"]
        best_val, epochs_since_best = st["best_val"], st["epochs_since_best"]
        history, stopped_early = st["history"], st.get("stopped_early", False)
        print(f"resumed from {last_path}: epoch {st['epoch']} done, best score {best_val:.3f}")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if stopped_early:
                break
            last_epoch = epoch
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device,
                desc=f"epoch {epoch}/{args.epochs}",
                mixup_alpha=args.mixup_alpha, amp=amp, scaler=scaler)
            val_res = evaluate(model, val_loader, device, tta=False, amp=amp)
            val_loss = val_res["overall"]["loss"]
            val_acc = val_res["overall"]["acc"]
            val_score = selection_score(val_res, args.select_metric)
            scheduler.step()
            elapsed = time.time() - t0
            history.append({
                "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": val_loss, "val_acc": val_acc, "val_score": val_score,
                "val_per_source": {k: {"acc": v["acc"], "macro_f1": v["macro_f1"], "n": v["n"]}
                                   for k, v in val_res.items() if k != "overall"},
                "lr": optimizer.param_groups[0]["lr"], "elapsed_sec": elapsed,
            })
            marker = ""
            if val_score > best_val:
                best_val = val_score
                epochs_since_best = 0
                torch.save({
                    "model_state": model.state_dict(),
                    "classes": CLASSES,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_score": val_score,
                    "select_metric": args.select_metric,
                    "img_size": args.img_size,
                    "face_dir": face_dir,
                    "crop_rule": CROP_RULE if face_dir else None,
                    "backbone": args.backbone,
                }, args.out_dir / "best.pt")
                marker = "  ✓ best"
            else:
                epochs_since_best += 1

            per_src = " ".join(f"{k}={v['acc']:.3f}(n={v['n']})"
                               for k, v in val_res.items() if k != "overall")
            print(f"epoch {epoch:3d}/{args.epochs}  "
                  f"tr_loss={tr_loss:.3f} tr_acc={tr_acc:.3f}  "
                  f"val_loss={val_loss:.3f} val_acc={val_acc:.3f} score={val_score:.3f}  "
                  f"[{per_src}]{marker}")

            if args.print_conf_every > 0 and epoch % args.print_conf_every == 0:
                print()
                print_confusion(val_res["overall"]["conf"],
                                title=f"val confusion @ epoch {epoch}")

            if args.patience > 0 and epochs_since_best >= args.patience:
                print(f"\n⏹ early stopping at epoch {epoch}: "
                      f"no val improvement for {args.patience} epochs "
                      f"(best {args.select_metric}={best_val:.3f})")
                stopped_early = True

            # Resume point (written after best.pt so both agree).
            torch.save({
                "model_state": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch, "best_val": best_val, "epochs_since_best": epochs_since_best,
                "history": history, "stopped_early": stopped_early,
            }, last_path)
            if stopped_early:
                break
    except KeyboardInterrupt:
        print(f"\n⏹ interrupted at epoch {last_epoch}")

    ckpt_path = args.out_dir / "best.pt"
    if not ckpt_path.exists():
        print("no best.pt saved — skipping final eval")
        return

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"\nloaded best.pt: epoch={ckpt['epoch']}, val_acc={ckpt['val_acc']:.3f}, "
          f"score={ckpt.get('val_score', float('nan')):.3f}"
          + ("  (TTA on)" if args.tta else ""))

    val_final = evaluate(model, val_loader, device, tta=args.tta, amp=amp)
    _print_results(val_final, "val (best ckpt)")

    test_res = evaluate(model, test_loader, device, tta=args.tta, amp=amp)
    _print_results(test_res, "test (best ckpt)")

    # ── Calibration: one temperature fitted on val (argmax unchanged) ──
    vl, vy, _ = collect_logits(model, val_loader, device, amp)
    tl, ty, _ = collect_logits(model, test_loader, device, amp)
    T = fit_temperature(vl, vy)
    calib = {
        "temperature": round(T, 4),
        "bias": [0.0] * len(CLASSES),
        "ece_val_before": ece(F.softmax(vl, 1), vy), "ece_val_after": ece(F.softmax(vl / T, 1), vy),
        "ece_test_before": ece(F.softmax(tl, 1), ty), "ece_test_after": ece(F.softmax(tl / T, 1), ty),
    }
    print(f"\ncalibration: T={T:.3f}  ECE val {calib['ece_val_before']:.3f} -> "
          f"{calib['ece_val_after']:.3f}  test {calib['ece_test_before']:.3f} -> "
          f"{calib['ece_test_after']:.3f}")
    ckpt["calibration"] = {"temperature": calib["temperature"], "bias": calib["bias"]}
    torch.save(ckpt, ckpt_path)

    out = {
        "history": history,
        "val_final": {k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                          "n": v["n"], "confusion_matrix": v["conf"].tolist()}
                      for k, v in val_final.items()},
        "test": {k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                     "n": v["n"], "confusion_matrix": v["conf"].tolist()}
                 for k, v in test_res.items()},
        "calibration": calib,
        "crop_rule": ckpt.get("crop_rule"),
        "best_val_score": best_val,
        "best_val_acc": float(ckpt["val_acc"]),
        "best_epoch": int(ckpt["epoch"]),
        "stopped_early": stopped_early,
        "last_epoch": last_epoch,
        "classes": CLASSES,
        "sources": SOURCES,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved: {args.out_dir/'best.pt'}, {args.out_dir/'history.json'}")


if __name__ == "__main__":
    main()
