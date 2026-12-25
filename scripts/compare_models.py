"""Paired comparison of two checkpoints on self-captured photos, with a
burst-level bootstrap confidence interval for the macro-F1 difference.

Same app code path as eval_self.py (webcam-sized frame → MTCNN → each
checkpoint's own crop rule + calibration). Frames from one capture burst are
near-duplicates, so the bootstrap resamples whole bursts, not frames.

Usage:
  python scripts/compare_models.py OLD.pt NEW.pt [--subjects user1 user5] [--n-boot 2000]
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "training"))

from backend.config import EMO_CLASSES, MIN_FACE_PX  # noqa: E402
from backend.engine_fer import crop_rect, load_checkpoint, pick_device, predict_batch, preprocess_face  # noqa: E402
from eval_loso import mtcnn_face  # noqa: E402
from eval_self import macro_f1, webcam_frame  # noqa: E402
from finetune import burst_ids  # noqa: E402
from shared.face_align import load_mtcnn  # noqa: E402


def predict_all(ckpt, samples, dev):
    model, meta = load_checkpoint(ckpt, dev)
    out = []
    for frame, box in samples:
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = crop_rect(box, W, H, meta["crop_rule"])
        prob = predict_batch(model, preprocess_face(frame[y1:y2, x1:x2]), dev, meta["calibration"])[0]
        out.append(int(np.argmax(prob)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new")
    ap.add_argument("--subjects", nargs="+", default=["user1", "user5"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[df["final_label"].isin(EMO_CLASSES) & df["subject"].isin(args.subjects)].copy()
    df["burst"] = df["subject"] + "_" + burst_ids(df).astype(str)

    # Same detector settings as the app (backend/engine_fer.py).
    mtcnn = load_mtcnn(keep_all=True, post_process=False, device="cpu", min_face_size=MIN_FACE_PX)
    samples, rows = [], []
    for i, r in df.iterrows():
        frame = webcam_frame(ROOT / "training" / r["filepath"])
        boxes, probs = mtcnn.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if boxes is None:
            continue
        samples.append((frame, mtcnn_face(boxes, probs, r["filepath"])))
        rows.append(i)
    df = df.loc[rows]
    y = df["final_label"].map(EMO_CLASSES.index).to_numpy()
    dev = pick_device()
    p_old, p_new = predict_all(args.old, samples, dev), predict_all(args.new, samples, dev)

    rng = np.random.default_rng(args.seed)
    print(f"old = {args.old}\nnew = {args.new}\n")
    print(f"{'subset':14s} {'n':>4s} {'bursts':>6s}  {'acc old→new':>14s}  {'macroF1 old→new':>16s}  {'ΔmacroF1 95% CI':>18s}  P(new>old)")
    for name, mask in [(s, (df["subject"] == s).to_numpy()) for s in args.subjects] + \
                      [("+".join(args.subjects), np.ones(len(df), bool))]:
        yy, po, pn, bb = y[mask], p_old[mask], p_new[mask], df["burst"].to_numpy()[mask]
        bursts = np.unique(bb)
        idx = {b: np.flatnonzero(bb == b) for b in bursts}
        deltas = []
        for _ in range(args.n_boot):
            take = np.concatenate([idx[b] for b in rng.choice(bursts, len(bursts))])
            deltas.append(macro_f1(yy[take], pn[take]) - macro_f1(yy[take], po[take]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        print(f"{name:14s} {mask.sum():4d} {len(bursts):6d}  {np.mean(po == yy):.3f}→{np.mean(pn == yy):.3f}   "
              f"{macro_f1(yy, po):.3f}→{macro_f1(yy, pn):.3f}     [{lo:+.3f}, {hi:+.3f}]   {np.mean(np.array(deltas) > 0):.2f}")


if __name__ == "__main__":
    main()
