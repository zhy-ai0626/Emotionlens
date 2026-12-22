"""Evaluate checkpoints on the self-captured photos the way the app sees them.

Each photo is placed in a 640x480 frame (like a webcam frame), MTCNN finds
the face, and the crop rule + calibration stored in the checkpoint are used
(backend.engine_fer.load_checkpoint / crop_rect / predict_batch) — the same
code path as the running app.

Per subject it prints accuracy and macro-F1. Read the subjects by role:
  user5 = test subject (never used for training or model selection) → fair
  user1 = validation subject (used to pick the best epoch)          → optimistic
  others = training subjects                                          → memorised

Usage:
  python scripts/eval_self.py final_outputs/best.pt path/to/new_best.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import EMO_CLASSES  # noqa: E402
from backend.engine_fer import crop_rect, load_checkpoint, pick_device, predict_batch, preprocess_face  # noqa: E402


def webcam_frame(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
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
        if (y == c).sum() == 0:
            continue
        tp = ((y == c) & (p == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / (y == c).sum()
        f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1))


def main(ckpts: list[str]) -> None:
    from shared.face_align import load_mtcnn
    df = pd.read_csv(ROOT / "training" / "prelabels.csv")
    df = df[df["final_label"].isin(EMO_CLASSES)]
    mtcnn = load_mtcnn(keep_all=False, post_process=False, device="cpu", min_face_size=60)
    dev = pick_device()

    # detect once per photo, reuse for every checkpoint
    samples = []
    for _, r in df.iterrows():
        frame = webcam_frame(ROOT / "training" / r["filepath"])
        boxes, _ = mtcnn.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if boxes is not None:
            samples.append((r["subject"], EMO_CLASSES.index(r["final_label"]), frame, boxes[0].tolist()))
    print(f"{len(samples)}/{len(df)} photos with a detected face\n")

    subjects = sorted({s for s, *_ in samples})
    header = "checkpoint".ljust(34) + "".join(f"{s:>16s}" for s in subjects)
    print(header + "\n" + " " * 34 + "".join(f"{'acc / macroF1':>16s}" for _ in subjects))
    for ck in ckpts:
        model, meta = load_checkpoint(ck, dev)
        y, p, subj = [], [], []
        for s, label, frame, box in samples:
            H, W = frame.shape[:2]
            x1, y1, x2, y2 = crop_rect(box, W, H, meta["crop_rule"])
            prob = predict_batch(model, preprocess_face(frame[y1:y2, x1:x2]), dev, meta["calibration"])[0]
            y.append(label); p.append(int(np.argmax(prob))); subj.append(s)
        y, p, subj = map(np.asarray, (y, p, subj))
        cells = "".join(f"{np.mean(p[subj == s] == y[subj == s]):>7.3f} / {macro_f1(y[subj == s], p[subj == s]):.3f}"
                        for s in subjects)
        name = Path(ck).parent.name + "/" + Path(ck).name
        print(f"{name[-33:]:34s}{cells}   [{meta['crop_rule']}, T={meta['calibration']['temperature']}]")


if __name__ == "__main__":
    main(sys.argv[1:])
