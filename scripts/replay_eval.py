"""Deterministic offline video / image-sequence replay evaluator.

Measures real-world serving behaviour end-to-end:
  * Segment 7-class & 3-class (pos/neu/neg) accuracy (when --labels CSV given)
  * Dominant emotion flicker rate (switches / minute)
  * Uncertain frame ratio (conf < UNCERTAIN_CONF_THRESH)
  * Per-frame latency (P50 / P95 ms) and effective FPS
  * Optional zero-shot neutral calibration over the first --neutral-calib-sec s

Usage:
  python scripts/replay_eval.py --source path/to/video.mp4 --model best
  python scripts/replay_eval.py --source training/raw/user5/s20260528_221649 --model best --fps 15
  python scripts/replay_eval.py --source synthetic --model best
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import (  # noqa: E402
    EMO_CLASSES, MODEL_REGISTRY, UNCERTAIN_CONF_THRESH, WEBCAM_TEMPERATURE,
)
from backend.engine_fer import EngineFER, FaceTracker, NeutralCalibrator  # noqa: E402
from backend.lenses.l1_cafeteria import CafeteriaMoodLens  # noqa: E402
from backend.lenses.l3_audience import AudienceReactionsLens  # noqa: E402
from backend.lenses.l6_dining_group import DiningGroupLens  # noqa: E402

POS_SET = {"happiness", "surprise"}
NEU_SET = {"neutral"}


def _to_3cls(emo: str) -> str:
    if emo in POS_SET:
        return "positive"
    if emo in NEU_SET:
        return "neutral"
    return "negative"


def _load_labels(path: Path | None) -> list[tuple[float, float, str]]:
    if path is None:
        return []
    segs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            segs.append((float(row["start_s"]), float(row["end_s"]), row["label"].strip()))
    return segs


def _gt_at(segs: list[tuple[float, float, str]], ts: float) -> str | None:
    for s, e, lbl in segs:
        if s <= ts <= e:
            return lbl
    return None


def _iter_frames(source: str, fps: float, max_frames: int):
    if source == "synthetic":
        imgs = sorted(p for p in (ROOT / "training" / "raw").glob("user5/*/*.jpg")
                      if not p.name.startswith("._"))[:max_frames]
        if imgs:
            for i, p in enumerate(imgs):
                im = cv2.imread(str(p))
                canvas = np.full((480, 640, 3), 200, np.uint8)
                h, w = im.shape[:2]
                s = min(320 / h, 320 / w)
                f = cv2.resize(im, (int(w * s), int(h * s)))
                canvas[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
                yield i / fps, canvas
        else:
            for i in range(min(20, max_frames)):
                yield i / fps, np.full((480, 640, 3), 180, np.uint8)
        return

    src_path = Path(source)
    if src_path.is_dir():
        imgs = sorted(p for p in src_path.rglob("*")
                      if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._"))
        for i, p in enumerate(imgs[:max_frames]):
            im = cv2.imread(str(p))
            if im is not None:
                yield i / fps, im
        return

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {source}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    idx = 0
    try:
        while idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx / vid_fps, frame
            idx += 1
    finally:
        cap.release()


def run_replay(args) -> dict:
    engine = EngineFER()
    model_key = args.model
    if model_key not in MODEL_REGISTRY and Path(model_key).is_file():
        from backend.engine_fer import load_checkpoint
        m, meta = load_checkpoint(model_key, engine.device)
        engine._loaded["__custom__"] = m
        engine._meta["__custom__"] = meta
        engine._labels["__custom__"] = Path(model_key).name
        engine.webcam_t["__custom__"] = args.webcam_temperature
        model_key = "__custom__"

    tracker = FaceTracker()
    calibrator = NeutralCalibrator(seconds=args.neutral_calib_sec) if args.neutral_calib_sec > 0 else None
    if calibrator is not None:
        calibrator.start()

    lens = None
    if args.lens == "m1":
        lens = CafeteriaMoodLens()
        lens.handle_control("start", ts=0.0)
    elif args.lens == "m3":
        lens = AudienceReactionsLens()
        lens.handle_control("start", ts=0.0)
    elif args.lens == "m6":
        lens = DiningGroupLens()
        lens.handle_control("start", ts=0.0)

    segs = _load_labels(args.labels)
    latencies_ms = []
    preds = []
    uncertain_n = 0
    detected_n = 0
    total_frames = 0
    gt_matches_7 = []
    gt_matches_3 = []
    last_ts = 0.0

    for ts, frame in _iter_frames(args.source, args.fps, args.max_frames):
        total_frames += 1
        last_ts = ts
        t0 = time.perf_counter()
        faces = engine.process_frame(
            frame, tracker, model_key=model_key,
            neutral_calibrator=calibrator, use_tta=args.tta, ts=ts,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if lens is not None:
            lens.add_frame(ts, faces[:1] if args.lens == "m1" else faces)
            lens.get_output(ts)

        if faces:
            detected_n += 1
            primary = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
            dom = primary["dominant"]
            preds.append((ts, dom))
            if primary.get("uncertain", primary["conf"] < UNCERTAIN_CONF_THRESH):
                uncertain_n += 1
            gt = _gt_at(segs, ts)
            if gt in EMO_CLASSES:
                gt_matches_7.append(int(dom == gt))
                gt_matches_3.append(int(_to_3cls(dom) == _to_3cls(gt)))

    switches = sum(1 for i in range(1, len(preds)) if preds[i][1] != preds[i - 1][1])
    span_min = max((preds[-1][0] - preds[0][0]) / 60.0, 1e-6) if len(preds) > 1 else 1.0
    flicker_per_min = switches / span_min if len(preds) > 1 else 0.0

    p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    summary = {
        "source": args.source,
        "model": args.model,
        "tta": args.tta,
        "total_frames": total_frames,
        "detected_frames": detected_n,
        "uncertain_rate": round(uncertain_n / max(detected_n, 1), 4),
        "flicker_per_min": round(flicker_per_min, 2),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "effective_fps": round(1000.0 / max(mean_ms, 1e-3), 2),
        "segment_acc_7": round(float(np.mean(gt_matches_7)), 4) if gt_matches_7 else None,
        "segment_acc_3": round(float(np.mean(gt_matches_3)), 4) if gt_matches_3 else None,
        "neutral_calib": calibrator.state_dict() if calibrator is not None else None,
    }
    if lens is not None:
        if args.lens in ("m1", "m6"):
            lens.handle_control("stop", ts=last_ts)
        summary["lens_output"] = lens.get_output(last_ts)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, image directory, or 'synthetic'")
    ap.add_argument("--model", default="best", help="registry key or path to .pt checkpoint")
    ap.add_argument("--webcam-temperature", type=float, default=WEBCAM_TEMPERATURE,
                    help="extra temperature for a .pt path (1 for a personalized model); registry models have their own")
    ap.add_argument("--labels", type=Path, default=None, help="optional CSV: start_s,end_s,label")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--lens", choices=["none", "m1", "m3", "m6"], default="none")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--neutral-calib-sec", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run_replay(args)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)


if __name__ == "__main__":
    main()
