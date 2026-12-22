"""Evaluate checkpoints or 6-fold LOSO models on all self-captured subjects.

Matches the exact serving preprocessing, crop/alignment rule, and calibration:
  * yunet_align5_224 -> YuNetDetector + align_face_5pt
  * facenet_margin20_224 / fixed_margin20 -> MTCNN + crop_rect (falls back to
    YuNet bbox if facenet-pytorch is not installed in the current environment)

Usage:
  python scripts/eval_loso.py --ckpts final_outputs/v2/best.pt
  python scripts/eval_loso.py --compare final_outputs/v2/best.pt final_outputs/v3/best.pt
  python scripts/eval_loso.py --loso-dir /path/to/loso_folds
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "training"))

from backend.config import (  # noqa: E402
    CROP_RULE_YUNET_ALIGN,
    EMO_CLASSES,
    MIN_FACE_PX,
    YUNET_MODEL_PATH,
)
from backend.engine_fer import (  # noqa: E402
    crop_rect,
    load_checkpoint,
    pick_device,
    predict_batch,
    preprocess_face,
)
from finetune import burst_ids  # noqa: E402
from shared.face_align import YuNetDetector, align_face_5pt, square_crop_face  # noqa: E402

POS_SET = {"happiness", "surprise"}
NEU_SET = {"neutral"}


def to_3class(idx: int) -> int:
    name = EMO_CLASSES[idx]
    if name in POS_SET:
        return 0
    if name in NEU_SET:
        return 1
    return 2


def webcam_frame(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    frame = np.full((480, 640, 3), 200, np.uint8)
    h, w = img.shape[:2]
    s = min(320 / h, 320 / w)
    f = cv2.resize(img, (int(w * s), int(h * s)))
    frame[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
    return frame


def macro_f1(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    f1 = []
    for c in range(len(EMO_CLASSES)):
        sup = int((y == c).sum())
        if sup == 0:
            continue
        tp = int(((y == c) & (p == c)).sum())
        pred_n = int((p == c).sum())
        prec = tp / pred_n if pred_n else 0.0
        rec = tp / sup
        f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1)) if f1 else 0.0


def ece_np(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if np.any(m):
            total += float(np.mean(m)) * abs(float(np.mean(conf[m])) - float(np.mean(acc[m])))
    return total


def _prepare_samples(df: pd.DataFrame) -> list[dict]:
    yunet = YuNetDetector(YUNET_MODEL_PATH) if Path(YUNET_MODEL_PATH).is_file() else None
    mtcnn = None
    try:
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(keep_all=True, post_process=False, device="cpu", min_face_size=MIN_FACE_PX)
    except ImportError:
        pass

    samples = []
    for _, r in df.iterrows():
        frame = webcam_frame(ROOT / "training" / str(r["filepath"]).replace("\\", "/"))
        y_det = yunet.detect(frame) if yunet is not None else []
        m_box = None
        if mtcnn is not None:
            boxes, probs = mtcnn.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if boxes is not None:
                m_box = boxes[int(np.argmax(probs))].tolist()
        samples.append({
            "subject": r["subject"],
            "burst": r["burst"],
            "y": EMO_CLASSES.index(r["final_label"]),
            "frame": frame,
            "yunet": y_det[0] if y_det else None,
            "mtcnn_box": m_box,
        })
    return samples


def _eval_ckpt_on_samples(ckpt_path: Path, samples: list[dict], dev: str, tta: bool) -> tuple[np.ndarray, dict]:
    model, meta = load_checkpoint(str(ckpt_path), dev)
    rule = meta["crop_rule"]
    sz = meta["img_size"]
    probs_out = []
    for s in samples:
        frame = s["frame"]
        H, W = frame.shape[:2]
        if rule == CROP_RULE_YUNET_ALIGN:
            if s["yunet"] is not None:
                crop = align_face_5pt(frame, s["yunet"]["landmarks"], s["yunet"]["bbox"], size=sz)
            else:
                crop = square_crop_face(frame, None, size=sz)
        else:
            box = s["mtcnn_box"]
            if box is None and s["yunet"] is not None:
                bx, by, bw, bh = s["yunet"]["bbox"]
                box = [bx, by, bx + bw, by + bh]
            if box is not None:
                x1, y1, x2, y2 = crop_rect(box, W, H, rule)
                crop = frame[y1:y2, x1:x2]
            else:
                crop = square_crop_face(frame, None, size=sz)
        p = predict_batch(model, preprocess_face(crop, sz), dev, meta["calibration"], use_tta=tta)[0]
        probs_out.append(p)
    return np.asarray(probs_out, dtype=np.float64), meta


def _print_summary(title: str, y: np.ndarray, probs: np.ndarray, subjects: np.ndarray):
    pred = probs.argmax(axis=1)
    y3 = np.array([to_3class(int(v)) for v in y])
    p3 = np.array([to_3class(int(v)) for v in pred])

    print(f"\n=== {title} ===")
    print(f"Pooled (n={len(y)}): acc={np.mean(pred == y):.3f}  macroF1={macro_f1(y, pred):.3f}  "
          f"3-class_acc={np.mean(p3 == y3):.3f}  ECE={ece_np(probs, y):.4f}")

    for s in sorted(np.unique(subjects)):
        m = subjects == s
        print(f"  {s:8s} (n={int(m.sum()):3d}): acc={np.mean(pred[m] == y[m]):.3f}  "
              f"macroF1={macro_f1(y[m], pred[m]):.3f}  "
              f"3cls={np.mean(p3[m] == y3[m]):.3f}")

    print("  Per-class recall & pred/true ratio:")
    for c, name in enumerate(EMO_CLASSES):
        t_n = int((y == c).sum())
        p_n = int((pred == c).sum())
        rec = float(np.mean(pred[y == c] == c)) if t_n else 0.0
        ratio = p_n / max(t_n, 1)
        flag = "  [!bias]" if (ratio > 1.5 or (t_n > 0 and rec < 0.25)) else ""
        print(f"    {name:>10s}: true={t_n:3d}  pred={p_n:3d} ({ratio:.2f}x)  rec={rec:.3f}{flag}")


def _bootstrap_compare(y: np.ndarray, p_old: np.ndarray, p_new: np.ndarray,
                       bursts: np.ndarray, subjects: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    print("\n=== Burst-level Bootstrap Comparison (old -> new) ===")
    print(f"{'subset':14s} {'n':>4s} {'bursts':>6s}  {'acc old->new':>14s}  {'F1 old->new':>14s}  {'ΔmacroF1 95% CI':>18s}  P(new>old)")
    subsets = [(s, subjects == s) for s in sorted(np.unique(subjects))] + [("ALL_SUBJECTS", np.ones(len(y), bool))]
    for name, mask in subsets:
        yy, po, pn, bb = y[mask], p_old[mask], p_new[mask], bursts[mask]
        ub = np.unique(bb)
        idx = {b: np.flatnonzero(bb == b) for b in ub}
        deltas = []
        for _ in range(n_boot):
            take = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
            deltas.append(macro_f1(yy[take], pn[take]) - macro_f1(yy[take], po[take]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        print(f"{name:14s} {int(mask.sum()):4d} {len(ub):6d}  "
              f"{np.mean(po == yy):.3f}->{np.mean(pn == yy):.3f}   "
              f"{macro_f1(yy, po):.3f}->{macro_f1(yy, pn):.3f}   "
              f"[{lo:+.3f}, {hi:+.3f}]   {np.mean(np.array(deltas) > 0):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", type=Path, default=[])
    ap.add_argument("--compare", nargs=2, type=Path, default=None, metavar=("OLD", "NEW"))
    ap.add_argument("--loso-dir", type=Path, default=None)
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[(df["reviewed"].astype(str).str.lower() == "true") & (df["final_label"].isin(EMO_CLASSES))].copy()
    df["burst"] = df["subject"] + "_" + burst_ids(df).astype(str)

    samples = _prepare_samples(df)
    y = np.array([s["y"] for s in samples])
    subjects = np.array([s["subject"] for s in samples])
    bursts = np.array([s["burst"] for s in samples])
    dev = pick_device()
    print(f"Prepared {len(samples)} frames across {len(np.unique(subjects))} subjects, {len(np.unique(bursts))} bursts (device={dev}, TTA={args.tta})")

    if args.loso_dir is not None:
        pooled_probs = np.zeros((len(samples), len(EMO_CLASSES)), dtype=np.float64)
        for subj in sorted(np.unique(subjects)):
            fold_ckpt = args.loso_dir / f"fold_{subj}" / "best.pt"
            if not fold_ckpt.is_file():
                raise FileNotFoundError(f"Missing LOSO fold checkpoint: {fold_ckpt}")
            m = subjects == subj
            sub_samples = [samples[i] for i in np.flatnonzero(m)]
            p_sub, _ = _eval_ckpt_on_samples(fold_ckpt, sub_samples, dev, args.tta)
            pooled_probs[m] = p_sub
        _print_summary(f"6-Fold LOSO ({args.loso_dir.name})", y, pooled_probs, subjects)

    for ck in args.ckpts:
        probs, meta = _eval_ckpt_on_samples(ck, samples, dev, args.tta)
        _print_summary(f"{ck} [{meta['backbone']}, {meta['crop_rule']}, T={meta['calibration']['temperature']}]",
                       y, probs, subjects)

    if args.compare is not None:
        old_ck, new_ck = args.compare
        p_old, m_old = _eval_ckpt_on_samples(old_ck, samples, dev, args.tta)
        p_new, m_new = _eval_ckpt_on_samples(new_ck, samples, dev, args.tta)
        _print_summary(f"OLD: {old_ck} [{m_old['crop_rule']}]", y, p_old, subjects)
        _print_summary(f"NEW: {new_ck} [{m_new['crop_rule']}]", y, p_new, subjects)
        _bootstrap_compare(y, p_old.argmax(1), p_new.argmax(1), bursts, subjects, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
