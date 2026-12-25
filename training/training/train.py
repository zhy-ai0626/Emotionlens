"""Train a 7-class facial emotion classifier (v3 pipeline).

Supports:
  * Soft-label cross-entropy (preserves FER+ 10-annotator vote distributions)
  * Backbones: resnet18, vgg16, efficientnet_b0, efficientnet_b2, convnext_tiny,
               and any timm:<model_name>
  * Warmup + differential backbone/head LR + CosineAnnealingLR
  * Model EMA (--ema-decay 0.999)
  * Logit-adjusted loss (--logit-adjust-tau 0.5)
  * Symmetric flip-consistency EAC regularization (--eac-weight 0.5)
  * Temperature + 7-class bias calibration (--calib-mode temp_bias)
  * Resumable checkpoints (--resume) & LOSO subject overrides (--val-subject/--test-subject)
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from dataset import CLASSES, SOURCES, SOURCE_TO_IDX, EmotionDataset, PROJECT_ROOT
from face_crop import CROP_RULE
from model import build_model

for _cand in (PROJECT_ROOT.parent, PROJECT_ROOT):
    if (_cand / "shared").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from shared.face_align import CROP_RULE_YUNET_ALIGN  # noqa: E402
from shared.models import get_head_parameters  # noqa: E402


class RandomJPEG:
    """Re-encode as JPEG at a random quality (webcam frames are JPEGs)."""

    def __init__(self, p: float = 0.4, quality=(35, 92)):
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
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        RandomJPEG(p=0.4),
    ] if webcam_aug else []
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2) if webcam_aug else transforms.ColorJitter(0.2, 0.2, 0.2),
        *extra,
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def _load_subject_split() -> dict[str, str]:
    with open(PROJECT_ROOT / "self_subject_split.json", encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


SELF_SUBJECT_SPLIT: dict[str, str] = _load_subject_split()


def split_self_only(
    prelabels_csv: Path,
    seed: int = 42,
    val_subject: str | None = None,
    test_subject: str | None = None,
):
    _ = seed
    df = pd.read_csv(prelabels_csv)
    df = df[df["reviewed"].astype(str).str.lower() == "true"]
    df = df[df["final_label"].isin(CLASSES)].copy()
    df["filepath"] = df["filepath"].str.replace("\\", "/", regex=False)

    if val_subject is not None or test_subject is not None:
        split_map = {}
        for s in sorted(df["subject"].unique()):
            if test_subject and s == test_subject:
                split_map[s] = "test"
            elif val_subject and s == val_subject:
                split_map[s] = "val"
            else:
                split_map[s] = "train"
        mode_desc = f"override(val={val_subject}, test={test_subject})"
    else:
        split_map = SELF_SUBJECT_SPLIT
        unknown = sorted(set(df["subject"].unique()) - split_map.keys())
        if unknown:
            print(f"WARNING: unregistered subjects {unknown}, defaulting them to train split.")
        mode_desc = "locked map"

    df["split"] = df["subject"].map(lambda s: split_map.get(s, "train"))
    by_split = {sp: sorted(df[df.split == sp]["subject"].unique().tolist())
                for sp in ("train", "val", "test")}
    print(f"self-only split ({mode_desc}): train={by_split['train']} "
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
        self.subjects = sorted(self.df["subject"].unique().tolist()) \
            if "subject" in self.df.columns else []
        self._soft_targets = self._build_soft_targets()
        self.check_face_files()


def atomic_save(obj, path: Path) -> None:
    """torch.save that never leaves a half-written file under the final name
    (a Colab session can end at any moment)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_resume_state(out_dir: Path, device) -> dict | None:
    """State of an interrupted run, or None to start over: last.pt and best.pt
    must both load, and best.pt must be the best epoch last.pt knows about."""
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if not last_path.exists():
        return None
    try:
        st = torch.load(last_path, map_location=device, weights_only=True)
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        want = max(st["history"], key=lambda e: e["val_score"])["epoch"]   # first maximum
        if best["epoch"] != want:
            raise ValueError(f"best.pt is epoch {best['epoch']}, expected {want}")
    except Exception as e:
        print(f"cannot resume ({type(e).__name__}: {e}) — starting over")
        return None
    return st


def self_subjects_by_split(train_ds, val_ds, test_ds) -> dict[str, list[str]]:
    """Who of the self-captured people is in which split. Stops if anybody is
    in two of them: the test score would then not be about a new person."""
    out = {}
    for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        own = ds.df[ds.df["_src_idx"] == SOURCE_TO_IDX["self"]]
        out[name] = sorted(own["subject"].unique().tolist()) if "subject" in own.columns else []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = set(out[a]) & set(out[b])
        if both:
            raise ValueError(f"subjects {sorted(both)} are in both {a} and {b}")
    return out


def class_weights(train_ds: EmotionDataset, device, mode: str = "inv") -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.array(train_ds.class_counts(), dtype=np.float64)
    counts[counts == 0] = 1
    w = counts.sum() / (len(counts) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w, dtype=torch.float32, device=device)


def class_log_prior(train_ds: EmotionDataset, device) -> torch.Tensor:
    counts = np.array(train_ds.class_counts(), dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    prior = counts / counts.sum()
    return torch.tensor(np.log(prior), dtype=torch.float32, device=device)


def macro_f1(conf) -> float:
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


EMOTIEFF_REMAP_IDX = [5, 4, 7, 6, 0, 2, 3]  # [neutral, happiness, surprise, sadness, anger, disgust, fear]


def _remap_emotieff_state_dict(raw_sd: dict, target_sd: dict) -> dict:
    """Remap an 8-class EmotiEffLib (VGGFace2+AffectNet) state_dict to our 7-class timm model."""
    clean = {}
    for k, v in raw_sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk == "classifier.0.weight":
            nk = "classifier.weight"
        elif nk == "classifier.0.bias":
            nk = "classifier.bias"
        clean[nk] = v

    mapped = {}
    missing = []
    for k, tv in target_sd.items():
        if k not in clean:
            missing.append(k)
            continue
        sv = clean[k]
        if k in ("classifier.weight", "classifier.bias") and sv.shape[0] == 8 and tv.shape[0] == len(CLASSES):
            sv = sv[EMOTIEFF_REMAP_IDX]
        if tuple(sv.shape) != tuple(tv.shape):
            raise ValueError(f"Shape mismatch for {k}: src={tuple(sv.shape)} vs dst={tuple(tv.shape)}")
        mapped[k] = sv.clone()
    if missing:
        raise RuntimeError(f"Missing {len(missing)} keys when loading EmotiEffLib weights: {missing[:5]}")
    return mapped


def _load_emotieff_into_model(model: nn.Module, model_name: str) -> None:
    import urllib.request
    ckpt_file = Path("/tmp") / f"{model_name}.pt"
    if not ckpt_file.is_file():
        url = f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/{model_name}.pt"
        print(f"downloading EmotiEffLib weights: {url}")
        urllib.request.urlretrieve(url, ckpt_file)
    obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    raw_sd = obj.state_dict() if hasattr(obj, "state_dict") else (obj.get("state_dict") or obj)
    mapped = _remap_emotieff_state_dict(raw_sd, model.state_dict())
    model.load_state_dict(mapped, strict=True)
    print(f"✓ initialized from EmotiEffLib {model_name} ({len(mapped)}/{len(mapped)} tensors mapped to {len(CLASSES)} classes)")


def selection_score(res: dict, metric: str, self_weight: float = 0.2) -> float:
    if metric == "acc":
        return res["overall"]["acc"]
    public = [res[k]["conf"] for k in ("ferplus", "rafdb", "extra") if k in res]
    pub_f1 = macro_f1(sum(public)) if public else None
    self_f1 = macro_f1(res["self"]["conf"]) if "self" in res else None
    if pub_f1 is not None and self_f1 is not None:
        return float((1.0 - self_weight) * pub_f1 + self_weight * self_f1)
    if pub_f1 is not None:
        return float(pub_f1)
    if self_f1 is not None:
        return float(self_f1)
    return macro_f1(res["overall"]["conf"])


def build_sampler(train_ds: EmotionDataset, self_oversample: float) -> WeightedRandomSampler | None:
    if self_oversample <= 1.0:
        return None
    src = train_ds.source_indices()
    self_idx = SOURCE_TO_IDX["self"]
    weights = [self_oversample if s == self_idx else 1.0 for s in src]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class ModelEMA:
    """Exponential moving average of model weights & buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for p_ema, p in zip(self.module.parameters(), model.parameters()):
            p_ema.mul_(d).add_(p.data, alpha=1.0 - d)
        for b_ema, b in zip(self.module.buffers(), model.buffers()):
            b_ema.copy_(b)


def mixup_soft(imgs: torch.Tensor, soft_targets: torch.Tensor, alpha: float):
    if alpha <= 0:
        return imgs, soft_targets
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    imgs_mixed = lam * imgs + (1.0 - lam) * imgs[idx]
    soft_mixed = lam * soft_targets + (1.0 - lam) * soft_targets[idx]
    return imgs_mixed, soft_mixed


def _smooth_one_hot(soft_targets: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0:
        return soft_targets
    k = soft_targets.size(1)
    is_one_hot = (soft_targets.max(dim=1, keepdim=True).values > 0.99).to(soft_targets.dtype)
    smoothed = (1.0 - eps) * soft_targets + eps / float(k)
    return is_one_hot * smoothed + (1.0 - is_one_hot) * soft_targets


def _to_input(imgs, device, amp):
    imgs = imgs.to(device, non_blocking=True)
    return imgs.to(memory_format=torch.channels_last) if amp else imgs


def _load_teachers(
    ckpt_paths: list[str],
    weights: list[float] | None,
    device: torch.device,
    amp: bool,
) -> list[dict]:
    """Load frozen calibrated teacher classifiers for online KD."""
    if not ckpt_paths:
        return []
    if weights is None:
        w_arr = [1.0] * len(ckpt_paths)
    else:
        if len(weights) != len(ckpt_paths):
            raise ValueError(
                f"teacher_weights length ({len(weights)}) != teacher_ckpts ({len(ckpt_paths)})"
            )
        w_arr = [float(w) for w in weights]
    w_sum = sum(w_arr)
    if w_sum <= 0:
        raise ValueError("teacher_weights sum must be > 0")
    w_arr = [w / w_sum for w in w_arr]

    teachers: list[dict] = []
    for p, w in zip(ckpt_paths, w_arr):
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        bb = ckpt.get("backbone") or "resnet18"
        sz = int(ckpt.get("img_size", 224))
        m = build_model(
            num_classes=len(CLASSES),
            pretrained=False,
            backbone=bb,
            drop_rate=0.0,
            img_size=sz,
        )
        m.load_state_dict(ckpt.get("model_state", ckpt))
        m = m.to(device).eval()
        if amp:
            m = m.to(memory_format=torch.channels_last)
        for param in m.parameters():
            param.requires_grad_(False)
        calib = ckpt.get("calibration") or {}
        temp = float(calib.get("temperature", 1.0))
        bias = torch.tensor(
            calib.get("bias", [0.0] * len(CLASSES)),
            dtype=torch.float32,
            device=device,
        ).view(1, -1)
        teachers.append({
            "model": m,
            "weight": w,
            "img_size": sz,
            "temp": temp,
            "bias": bias,
            "path": str(p),
            "backbone": bb,
        })
    return teachers


@torch.no_grad()
def _teacher_ensemble_logits(
    teachers: list[dict],
    imgs: torch.Tensor,
    amp: bool,
) -> torch.Tensor:
    """Weighted calibrated ensemble logits from frozen teachers on the same batch."""
    z_ens = torch.zeros((imgs.size(0), len(CLASSES)), dtype=torch.float32, device=imgs.device)
    resized_cache: dict[int, torch.Tensor] = {int(imgs.shape[-1]): imgs}
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        for t in teachers:
            sz = int(t["img_size"])
            if sz not in resized_cache:
                resized_cache[sz] = F.interpolate(
                    imgs, size=(sz, sz), mode="bilinear", align_corners=False
                )
            z = t["model"](resized_cache[sz]).float()
            z_cal = (z + t["bias"]) / float(t["temp"])
            z_ens = z_ens + float(t["weight"]) * z_cal
    return z_ens


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    desc,
    *,
    class_w: torch.Tensor | None = None,
    log_prior: torch.Tensor | None = None,
    logit_adjust_tau: float = 0.0,
    label_smoothing: float = 0.05,
    mixup_alpha: float = 0.0,
    eac_weight: float = 0.0,
    grad_clip: float = 0.0,
    teachers: list[dict] | None = None,
    kd_alpha: float = 0.0,
    kd_temp: float = 2.5,
    amp: bool = False,
    scaler=None,
    ema: ModelEMA | None = None,
):
    model.train()
    total_loss = correct = total = 0
    for imgs, _labels, soft_targets, _src in tqdm(loader, desc=desc, leave=False):
        imgs = _to_input(imgs, device, amp)
        soft_targets = soft_targets.to(device, non_blocking=True)
        soft_targets = _smooth_one_hot(soft_targets, label_smoothing)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            imgs_in, targets_in = mixup_soft(imgs, soft_targets, mixup_alpha)
            logits = model(imgs_in)
            logits_adj = logits
            if logit_adjust_tau > 0 and log_prior is not None:
                logits_adj = logits + logit_adjust_tau * log_prior

            log_probs = F.log_softmax(logits_adj.float(), dim=1)
            per_sample = -(targets_in * log_probs).sum(dim=1)
            if class_w is not None:
                sample_w = class_w[targets_in.argmax(dim=1)]
                per_sample = per_sample * sample_w
            ce_loss = per_sample.mean()

            if teachers and kd_alpha > 0:
                z_ens = _teacher_ensemble_logits(teachers, imgs_in, amp)
                p_t = F.softmax(z_ens / float(kd_temp), dim=1)
                log_p_s = F.log_softmax(logits.float() / float(kd_temp), dim=1)
                kd_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (float(kd_temp) ** 2)
                loss = (1.0 - float(kd_alpha)) * ce_loss + float(kd_alpha) * kd_loss
            else:
                loss = ce_loss

            if eac_weight > 0:
                logits_flip = model(torch.flip(imgs_in, dims=[-1]))
                p = F.softmax(logits.float(), dim=1).clamp_min(1e-7)
                pf = F.softmax(logits_flip.float(), dim=1).clamp_min(1e-7)
                kl1 = F.kl_div(pf.log(), p.detach(), reduction="batchmean")
                kl2 = F.kl_div(p.log(), pf.detach(), reduction="batchmean")
                loss = loss + eac_weight * 0.5 * (kl1 + kl2)

            correct += (logits.argmax(1) == targets_in.argmax(1)).sum().item()

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.item()) * imgs.size(0)
        total += imgs.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def collect_logits(model, loader, device, amp=False, tta=False):
    """(logits float32 [N,7], labels [N], sources [N]) on CPU."""
    model.eval()
    out_l, out_y, out_s = [], [], []
    for imgs, labels, _soft, sources in loader:
        imgs = _to_input(imgs, device, amp)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(imgs).float()
            if tta:
                logits_f = model(torch.flip(imgs, dims=[-1])).float()
                logits = 0.5 * (logits + logits_f)
        out_l.append(logits.cpu())
        out_y.append(labels)
        out_s.append(torch.as_tensor(sources))
    return torch.cat(out_l), torch.cat(out_y), torch.cat(out_s)


def fit_temperature(logits, labels) -> float:
    """Single softmax temperature minimising NLL (Guo et al., 2017)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp().clamp(0.5, 5.0), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().clamp(0.5, 5.0).item())


def fit_calibration(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sources: torch.Tensor | None = None,
    mode: str = "temp_bias",
) -> dict:
    """Fit calibration matching engine_fer.py: softmax((logits + bias) / T)."""
    n_classes = logits.size(1)
    if mode == "temp":
        T = fit_temperature(logits, labels)
        return {"temperature": round(T, 4), "bias": [0.0] * n_classes}

    # Source-balanced weights: give self-val 50% total weight when present (>=20 samples)
    w = torch.ones(len(labels), dtype=torch.float32)
    if sources is not None:
        self_mask = sources == SOURCE_TO_IDX["self"]
        n_self = int(self_mask.sum())
        n_pub = int((~self_mask).sum())
        if n_self >= 20 and n_pub > 0:
            w[self_mask] = 0.5 / float(n_self)
            w[~self_mask] = 0.5 / float(n_pub)
            w = w * float(len(labels))

    log_t = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([log_t, bias], lr=0.1, max_iter=250)

    def closure():
        opt.zero_grad()
        T = log_t.exp().clamp(0.5, 5.0)
        b = bias - bias.mean()
        scaled = (logits + b) / T
        nll = (F.cross_entropy(scaled, labels, reduction="none") * w).mean()
        reg = 0.05 * b.pow(2).sum() + 0.01 * log_t.pow(2).sum()
        loss = nll + reg
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        T = float(log_t.exp().clamp(0.5, 5.0).item())
        b = (bias - bias.mean()).clamp(-1.5, 1.5).tolist()
    return {
        "temperature": round(T, 4),
        "bias": [round(float(x), 4) for x in b],
    }


def ece(probs, labels, n_bins: int = 15) -> float:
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
    model.eval()
    nll = nn.CrossEntropyLoss(reduction="none")
    keys = ["overall"] + SOURCES
    acc = {k: {"loss_sum": 0.0, "correct": 0, "total": 0,
               "conf": torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)}
           for k in keys}

    for imgs, labels, _soft, sources in loader:
        imgs = _to_input(imgs, device, amp)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(imgs).float()
            if tta:
                logits_f = model(torch.flip(imgs, dims=[-1])).float()
                logits = 0.5 * (logits + logits_f)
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


def _infer_crop_rule(face_dir: str | None) -> str | None:
    if not face_dir:
        return None
    manifest = PROJECT_ROOT / face_dir / "crop_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text())
            if data.get("crop_rule"):
                return data["crop_rule"]
        except Exception:
            pass
    if "align" in face_dir:
        return CROP_RULE_YUNET_ALIGN
    return CROP_RULE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset")
    ap.add_argument("--self-only", action="store_true")
    ap.add_argument("--val-subject", default=None)
    ap.add_argument("--test-subject", default=None)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.2)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--drop-rate", type=float, default=0.2)
    ap.add_argument("--drop-path-rate", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--print-conf-every", type=int, default=5)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--self-oversample", type=float, default=4.0)
    ap.add_argument("--mixup-alpha", type=float, default=0.2)
    ap.add_argument("--backbone", default="convnext_tiny",
                    help="resnet18, efficientnet_b0, efficientnet_b2, convnext_tiny, vgg16, or timm:<name>")
    ap.add_argument("--face-crop", action="store_true",
                    help="use raw_face/ (or --face-dir) instead of raw/")
    ap.add_argument("--face-dir", default=None,
                    help="override face directory under PROJECT_ROOT (e.g. raw_face_align)")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--webcam-aug", action="store_true")
    ap.add_argument("--class-weights", choices=["inv", "sqrt", "none"], default="none")
    ap.add_argument("--logit-adjust-tau", type=float, default=0.5)
    ap.add_argument("--eac-weight", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--calib-mode", choices=["temp", "temp_bias"], default="temp_bias")
    ap.add_argument("--select-metric", choices=["acc", "macro_f1"], default="macro_f1")
    ap.add_argument("--self-select-weight", type=float, default=0.2,
                    help="weight on self val macro-F1 in selection_score (default 0.2)")
    ap.add_argument("--init-emotieff", default="",
                    help="optional EmotiEffLib checkpoint name (e.g. enet_b0_8_best_vgaf)")
    ap.add_argument("--teacher-ckpts", nargs="*", default=[],
                    help="optional frozen teacher checkpoint paths for online KD")
    ap.add_argument("--teacher-weights", default="",
                    help="optional comma-separated weights matching --teacher-ckpts")
    ap.add_argument("--kd-alpha", type=float, default=0.5,
                    help="blend weight on KD loss when --teacher-ckpts is set")
    ap.add_argument("--kd-temp", type=float, default=2.5,
                    help="distillation softmax temperature")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true")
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

    face_dir = args.face_dir or ("raw_face" if args.face_crop else None)
    crop_rule = _infer_crop_rule(face_dir)

    print(f"device: {device}  amp: {amp}  backbone: {args.backbone}")
    print(f"flags: face_dir={face_dir} (crop_rule={crop_rule})  "
          f"self_oversample={args.self_oversample}  tau={args.logit_adjust_tau}  "
          f"eac={args.eac_weight}  ema={args.ema_decay}  calib={args.calib_mode}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = make_transforms(args.img_size, webcam_aug=args.webcam_aug)

    if args.self_only:
        prelabels = PROJECT_ROOT / "prelabels.csv"
        if not prelabels.exists():
            raise FileNotFoundError(f"{prelabels} not found")
        df = split_self_only(prelabels, seed=args.seed,
                             val_subject=args.val_subject, test_subject=args.test_subject)
        train_ds = _SplitDataset(df[df.split == "train"], train_tf, face_dir=face_dir)
        val_ds = _SplitDataset(df[df.split == "val"], eval_tf, face_dir=face_dir)
        test_ds = _SplitDataset(df[df.split == "test"], eval_tf, face_dir=face_dir)
    else:
        for split in ["train", "val", "test"]:
            p = args.data_dir / f"{split}.csv"
            if not p.exists():
                raise FileNotFoundError(
                    f"{p} not found. Run `python ../merge_ferplus.py ...` first, or use `--self-only`.")
        train_ds = EmotionDataset(args.data_dir / "train.csv", train_tf, face_dir=face_dir)
        val_ds = EmotionDataset(args.data_dir / "val.csv", eval_tf, face_dir=face_dir)
        test_ds = EmotionDataset(args.data_dir / "test.csv", eval_tf, face_dir=face_dir)

    subjects = self_subjects_by_split(train_ds, val_ds, test_ds)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    print(f"self-captured people: {subjects}")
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
        num_workers=args.num_workers, pin_memory=pin, drop_last=len(train_ds) >= args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=pin)

    model = build_model(num_classes=len(CLASSES), pretrained=(not args.init_emotieff),
                        backbone=args.backbone, drop_rate=args.drop_rate,
                        img_size=args.img_size, drop_path_rate=args.drop_path_rate).to(device)
    if args.init_emotieff:
        model_cpu = model.to("cpu")
        _load_emotieff_into_model(model_cpu, args.init_emotieff)
        model = model_cpu.to(device)
    if amp:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    scaler = torch.amp.GradScaler("cuda") if amp else None
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    t_weights = [float(x) for x in args.teacher_weights.split(",") if x.strip()] \
        if args.teacher_weights.strip() else None
    teachers = _load_teachers(args.teacher_ckpts, t_weights, device, amp)
    if teachers:
        print(f"KD enabled (alpha={args.kd_alpha}, T={args.kd_temp}):")
        for t in teachers:
            print(f"  teacher weight={t['weight']:.3f}  backbone={t['backbone']}  "
                  f"img={t['img_size']}  T={t['temp']:.4f}  path={t['path']}")

    cw = class_weights(train_ds, device, args.class_weights)
    lp = class_log_prior(train_ds, device) if args.logit_adjust_tau > 0 else None

    head_params, bb_params = get_head_parameters(model, args.backbone)
    param_groups = [{"params": head_params, "lr": args.lr}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": args.lr * args.backbone_lr_mult})
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)

    warmup = min(args.warmup_epochs, max(0, args.epochs - 1))
    if warmup > 0:
        sched_w = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        sched_c = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - warmup))
        scheduler = SequentialLR(optimizer, schedulers=[sched_w, sched_c], milestones=[warmup])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = -1.0
    epochs_since_best = 0
    history = []
    stopped_early = False
    last_epoch = 0
    start_epoch = 1
    t0 = time.time()

    zero_shot_val = zero_shot_test = None
    last_path = args.out_dir / "last.pt"
    st = load_resume_state(args.out_dir, device) if args.resume else None
    if st is not None:
        model.load_state_dict(st["model_state"])
        if ema is not None and st.get("ema_state"):
            ema.module.load_state_dict(st["ema_state"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_epoch, last_epoch = st["epoch"] + 1, st["epoch"]
        best_val, epochs_since_best = st["best_val"], st["epochs_since_best"]
        history, stopped_early = st["history"], st.get("stopped_early", False)
        zero_shot_val, zero_shot_test = st.get("zero_shot", (None, None))
        print(f"resumed from {last_path}: epoch {st['epoch']} done, best score {best_val:.3f}")

    if args.init_emotieff and start_epoch == 1:
        zero_shot_val = evaluate(model, val_loader, device, tta=args.tta, amp=amp)
        zero_shot_test = evaluate(model, test_loader, device, tta=args.tta, amp=amp)
        _print_results(zero_shot_val, "epoch 0 zero-shot val")
        _print_results(zero_shot_test, "epoch 0 zero-shot test")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if stopped_early:
                break
            last_epoch = epoch
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, optimizer, device,
                desc=f"epoch {epoch}/{args.epochs}",
                class_w=cw, log_prior=lp, logit_adjust_tau=args.logit_adjust_tau,
                label_smoothing=args.label_smoothing, mixup_alpha=args.mixup_alpha,
                eac_weight=args.eac_weight, grad_clip=args.grad_clip,
                teachers=teachers, kd_alpha=args.kd_alpha, kd_temp=args.kd_temp,
                amp=amp, scaler=scaler, ema=ema,
            )
            eval_model = ema.module if ema is not None else model
            val_res = evaluate(eval_model, val_loader, device, tta=False, amp=amp)
            val_loss = val_res["overall"]["loss"]
            val_acc = val_res["overall"]["acc"]
            val_score = selection_score(val_res, args.select_metric, self_weight=args.self_select_weight)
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
                sd = {k: v.detach().cpu() for k, v in eval_model.state_dict().items()}
                atomic_save({
                    "model_state": sd,
                    "classes": CLASSES,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_score": val_score,
                    "select_metric": args.select_metric,
                    "img_size": args.img_size,
                    "face_dir": face_dir,
                    "crop_rule": crop_rule,
                    "backbone": args.backbone,
                    "ema": ema is not None,
                    "self_subjects": subjects,
                    "teachers": [t["path"] for t in teachers],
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

            atomic_save({
                "model_state": model.state_dict(),
                "ema_state": ema.module.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch, "best_val": best_val, "epochs_since_best": epochs_since_best,
                "history": history, "stopped_early": stopped_early,
                "zero_shot": (zero_shot_val, zero_shot_test),
            }, last_path)
            if stopped_early:
                break
    except KeyboardInterrupt:
        print(f"\n⏹ interrupted at epoch {last_epoch}")

    ckpt_path = args.out_dir / "best.pt"
    if not ckpt_path.exists():
        print("no best.pt saved — skipping final eval")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    eval_model = build_model(num_classes=len(CLASSES), pretrained=False,
                             backbone=args.backbone, drop_rate=args.drop_rate,
                             img_size=args.img_size, drop_path_rate=args.drop_path_rate).to(device)
    eval_model.load_state_dict(ckpt["model_state"])
    if amp:
        eval_model = eval_model.to(memory_format=torch.channels_last)
    print(f"\nloaded best.pt: epoch={ckpt['epoch']}, val_acc={ckpt['val_acc']:.3f}, "
          f"score={ckpt.get('val_score', float('nan')):.3f}"
          + ("  (TTA on)" if args.tta else ""))

    val_final = evaluate(eval_model, val_loader, device, tta=args.tta, amp=amp)
    _print_results(val_final, "val (best ckpt)")

    test_res = evaluate(eval_model, test_loader, device, tta=args.tta, amp=amp)
    _print_results(test_res, "test (best ckpt)")

    vl, vy, vs = collect_logits(eval_model, val_loader, device, amp, tta=args.tta)
    tl, ty, _ = collect_logits(eval_model, test_loader, device, amp, tta=args.tta)
    calib_params = fit_calibration(vl, vy, vs, mode=args.calib_mode)
    T = calib_params["temperature"]
    b = torch.tensor(calib_params["bias"], dtype=torch.float32)
    calib = {
        **calib_params,
        "ece_val_before": ece(F.softmax(vl, 1), vy),
        "ece_val_after": ece(F.softmax((vl + b) / T, 1), vy),
        "ece_test_before": ece(F.softmax(tl, 1), ty),
        "ece_test_after": ece(F.softmax((tl + b) / T, 1), ty),
    }
    print(f"\ncalibration ({args.calib_mode}): T={T:.3f} bias={calib['bias']}  "
          f"ECE val {calib['ece_val_before']:.3f} -> {calib['ece_val_after']:.3f}  "
          f"test {calib['ece_test_before']:.3f} -> {calib['ece_test_after']:.3f}")
    ckpt["calibration"] = {"temperature": calib["temperature"], "bias": calib["bias"]}
    atomic_save(ckpt, ckpt_path)

    out = {
        "history": history,
        "zero_shot_val": None if zero_shot_val is None else {
            k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                "n": v["n"], "confusion_matrix": v["conf"].tolist()}
            for k, v in zero_shot_val.items()
        },
        "zero_shot_test": None if zero_shot_test is None else {
            k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                "n": v["n"], "confusion_matrix": v["conf"].tolist()}
            for k, v in zero_shot_test.items()
        },
        "val_final": {k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                          "n": v["n"], "confusion_matrix": v["conf"].tolist()}
                      for k, v in val_final.items()},
        "test": {k: {"loss": v["loss"], "acc": v["acc"], "macro_f1": v["macro_f1"],
                     "n": v["n"], "confusion_matrix": v["conf"].tolist()}
                 for k, v in test_res.items()},
        "calibration": calib,
        "kd": None if not teachers else {
            "alpha": float(args.kd_alpha),
            "temp": float(args.kd_temp),
            "teachers": [
                {"path": t["path"], "backbone": t["backbone"], "weight": t["weight"],
                 "img_size": t["img_size"], "temp": t["temp"]}
                for t in teachers
            ],
        },
        "self_subjects": subjects,
        "crop_rule": ckpt.get("crop_rule"),
        "backbone": args.backbone,
        "best_val_score": best_val,
        "best_val_acc": float(ckpt["val_acc"]),
        "best_epoch": int(ckpt["epoch"]),
        "stopped_early": stopped_early,
        "last_epoch": last_epoch,
        "classes": CLASSES,
        "sources": SOURCES,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    tmp = args.out_dir / "history.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, args.out_dir / "history.json")
    print(f"\nsaved: {args.out_dir/'best.pt'}, {args.out_dir/'history.json'}")


if __name__ == "__main__":
    main()
