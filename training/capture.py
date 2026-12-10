"""Webcam emotion data collection tool with English UI and class-balance helpers.

Two modes
---------
posed   Pick a class with keys 1-8 and auto-burst N frames; per-class
        progress is shown to keep the dataset balanced
candid  Snap one frame every --interval seconds, no label

Features
--------
- Live per-class counts on the webcam window (so you can see what's missing)
- Shutter sound (macOS afplay; otherwise terminal bell)
- Subject ID validation (must match user1..user99 to prevent typos)
- Blur filter (frames with Laplacian variance below threshold are dropped)
- Prints camera resolution + FPS on start
- Optional 3-2-1 countdown (--countdown)
- 'u' to undo the most recent burst
- Per-class summary on exit, flagging missing / under-collected classes

Class names (happiness/anger/...) are kept in English because they are
also used as directory names and must match FERPlus.

Examples
--------
    python capture.py --subject user1 --mode posed
    python capture.py --subject user1 --mode posed --target 12 --countdown 3
    python capture.py --subject user2 --mode candid --duration 30
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

CLASSES = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt",
]

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "raw"
MANIFEST = ROOT / "captures.csv"

# Haar cascade face detector (OpenCV bundled)
# https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
MARGIN_RATIO = 0.25
MIN_FACE_SIZE = (80, 80)

DEFAULT_TARGET_PER_CLASS = 15
BLUR_THRESHOLD_DEFAULT = 100.0
SUBJECT_PATTERN = re.compile(r"^user[1-9]\d*$")  # user1..user99
SOUND_FILE_MAC = "/System/Library/Sounds/Tink.aiff"


def ensure_manifest() -> None:
    if MANIFEST.exists():
        return
    with MANIFEST.open("w", newline="") as f:
        csv.writer(f).writerow(
            ["filepath", "subject", "session", "mode", "capture_label", "timestamp"]
        )


def append_manifest(rows: list[list]) -> None:
    if not rows:
        return
    with MANIFEST.open("a", newline="") as f:
        csv.writer(f).writerows(rows)


def detect_largest_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=MIN_FACE_SIZE
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda b: b[2] * b[3])


def crop_face(frame, bbox):
    x, y, w, h = bbox
    mx, my = int(w * MARGIN_RATIO), int(h * MARGIN_RATIO)
    H, W = frame.shape[:2]
    return frame[max(0, y - my): min(H, y + h + my),
                 max(0, x - mx): min(W, x + w + mx)]


def save_face(frame, out_path: Path) -> bool:
    bbox = detect_largest_face(frame)
    if bbox is None:
        return False
    crop = crop_face(frame, bbox)
    cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return True


def is_blurry(frame_bgr, threshold: float) -> bool:
    if threshold <= 0:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def play_shutter_sound(enabled: bool) -> None:
    if not enabled:
        return
    if os.path.exists(SOUND_FILE_MAC):
        subprocess.Popen(
            ["afplay", SOUND_FILE_MAC],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        print("\a", end="", flush=True)


def print_camera_info(cap) -> None:
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    print(f"camera: {w}x{h} @ {fps:.0f}fps")
    if h < 480:
        print("   WARN: low resolution; move closer so the face fills the frame")
    elif h >= 1080:
        print("   1080p+ high resolution; good")


def validate_subject(subject: str, allow_any: bool) -> None:
    if allow_any or SUBJECT_PATTERN.match(subject):
        return
    raise SystemExit(
        f"\nERROR: subject ID '{subject}' does not match the required format.\n"
        f"   Must be user1, user2, ..., user99 (lowercase 'user' + number).\n"
        f"   Pass --allow-any-subject to bypass this check (debug only)."
    )


def _draw_text_lines(frame, lines, color_bgr=(0, 255, 255)):
    out = frame.copy()
    for i, text in enumerate(lines):
        cv2.putText(out, text, (20, 40 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)
    return out


def overlay(frame, lines):
    out = frame.copy()
    bbox = detect_largest_face(frame)
    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return _draw_text_lines(out, lines)


def build_counts_lines(class_counts: Counter, target: int) -> list[str]:
    """Two-line per-class count display, classes 1-4 on line 1, 5-8 on line 2."""
    def fmt(i, cls):
        n = class_counts.get(cls, 0)
        if n >= target:
            marker = "OK"
        elif n == 0:
            marker = "!!"
        else:
            marker = "  "
        return f"{i+1}:{n:>2}{marker}"
    line_a = "  ".join(fmt(i, CLASSES[i]) for i in range(4))
    line_b = "  ".join(fmt(i, CLASSES[i]) for i in range(4, 8))
    return [line_a, line_b]


def _capture_burst(cap, out_dir, subject, session, label, n,
                   counter, blur_threshold):
    """Capture n frames; skip blurry / faceless ones. Returns (new_counter, rows_added)."""
    rows = []
    saved = 0
    attempts = 0
    while saved < n and attempts < n * 4:
        attempts += 1
        ok, frame = cap.read()
        if not ok:
            continue
        if is_blurry(frame, blur_threshold):
            print(f"  ! frame too blurry (laplacian < {blur_threshold}), skipping")
            time.sleep(0.1)
            continue
        candidate_idx = counter + 1
        path = out_dir / f"{candidate_idx:04d}.jpg"
        if save_face(frame, path):
            counter = candidate_idx
            saved += 1
            rows.append([
                str(path.relative_to(ROOT)),
                subject, session, "posed", label,
                datetime.now().isoformat(timespec="seconds"),
            ])
        else:
            print("  ! no face detected, skipping")
        time.sleep(0.25)
    return counter, rows


def undo_last_burst(last_burst, rows, class_counts):
    """Delete files + remove rows for the most recent burst."""
    if not last_burst:
        print("  (nothing to undo)")
        return rows, 0
    deleted = 0
    for row in last_burst:
        rel = row[0]
        label = row[4]
        full = ROOT / rel
        try:
            full.unlink(missing_ok=True)
            deleted += 1
        except Exception as e:
            print(f"  ! failed to delete {full}: {e}")
        class_counts[label] = max(0, class_counts.get(label, 0) - 1)
    keep_paths = {row[0] for row in last_burst}
    rows = [r for r in rows if r[0] not in keep_paths]
    print(f"  undone: removed {deleted} images")
    return rows, deleted


def print_session_summary(class_counts: Counter, target: int,
                          subject: str) -> None:
    print("\n=== session summary ===")
    missing, low, ok = [], [], []
    for cls in CLASSES:
        n = class_counts.get(cls, 0)
        if n == 0:
            tag = "MISSING"
            missing.append(cls)
        elif n < max(1, target // 2):
            tag = f"low (<{target // 2})"
            low.append(cls)
        elif n >= target:
            tag = "OK"
            ok.append(cls)
        else:
            tag = f"({n}/{target})"
        print(f"  {cls:>10s}: {n:>3} images  {tag}")
    total = sum(class_counts.values())
    print(f"  {'total':>10s}: {total:>3} images  / target {target * 8}")

    if missing or low:
        print()
        if missing:
            print(f"MISSING classes: {', '.join(missing)}")
        if low:
            print(f"low classes   : {', '.join(low)}")
        print(f"\nSuggested next run: python capture.py --subject {subject} --mode posed")
    elif len(ok) == len(CLASSES):
        print("\nAll 8 classes are at target; you can stop.")


def posed_mode(subject: str, session: str, burst: int, target: int,
               countdown_sec: float, blur_threshold: float,
               sound: bool) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "could not open the webcam (index 0). "
            "Check System Settings -> Privacy & Security -> Camera permission."
        )
    print_camera_info(cap)

    out_dir = RAW_DIR / subject / session
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== POSED mode (key-driven labelling) ===")
    print(f"subject: {subject}   session: {session}")
    print(f"burst: {burst} frames   target per class: {target}   total target: {target * 8}")
    print(f"blur threshold: {blur_threshold}   countdown: {countdown_sec}s   "
          f"sound: {'on' if sound else 'off'}")
    for i, cls in enumerate(CLASSES, 1):
        print(f"  {i}: {cls}")
    print("Keys: 1-8 select class + shoot | SPACE re-shoot | u undo | n next class | ESC quit")
    print("\nNOTE: click the webcam window to give it focus, otherwise keys are ignored.\n")

    target_idx = 0
    counter = 0
    rows: list[list] = []
    class_counts: Counter = Counter()
    last_burst: list[list] = []

    pending = None  # (label_idx, fire_at_time) when a countdown is running
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            cur = CLASSES[target_idx]
            curr_n = class_counts.get(cur, 0)
            total = sum(class_counts.values())
            counts_a, counts_b = build_counts_lines(class_counts, target)

            display_lines = [
                f"[{target_idx + 1}] {cur}   {curr_n}/{target} current   "
                f"{total}/{target * 8} total",
                counts_a,
                counts_b,
                "1-8 shoot | SPACE re-shoot | u undo | n next | ESC quit",
            ]

            # Countdown active
            if pending is not None:
                fire_at = pending[1]
                remaining = fire_at - time.time()
                if remaining <= 0:
                    label_idx = pending[0]
                    pending = None
                    counter, new = _capture_burst(
                        cap, out_dir, subject, session,
                        CLASSES[label_idx], burst, counter, blur_threshold,
                    )
                    if new:
                        rows.extend(new)
                        for r in new:
                            class_counts[r[4]] += 1
                        last_burst = list(new)
                        play_shutter_sound(sound)
                else:
                    display_lines.insert(
                        0, f"countdown {int(remaining) + 1} ...  hold the expression!"
                    )

            cv2.imshow("Capture (POSED)", overlay(frame, display_lines))

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

            if pending is not None:
                # During countdown only ESC is honored (handled above)
                continue

            if key == ord("n"):
                target_idx = (target_idx + 1) % len(CLASSES)
            elif key == ord("u"):
                rows, _ = undo_last_burst(last_burst, rows, class_counts)
                last_burst = []
            elif key == ord(" ") or ord("1") <= key <= ord("8"):
                if key == ord(" "):
                    label_idx = target_idx
                else:
                    label_idx = key - ord("1")
                    target_idx = label_idx
                if countdown_sec > 0:
                    pending = (label_idx, time.time() + countdown_sec)
                else:
                    counter, new = _capture_burst(
                        cap, out_dir, subject, session,
                        CLASSES[label_idx], burst, counter, blur_threshold,
                    )
                    if new:
                        rows.extend(new)
                        for r in new:
                            class_counts[r[4]] += 1
                        last_burst = list(new)
                        play_shutter_sound(sound)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        append_manifest(rows)

    print(f"\nsaved {len(rows)} images to {out_dir}")
    print_session_summary(class_counts, target, subject)


def candid_mode(subject: str, session: str, interval: float,
                duration: float, blur_threshold: float, sound: bool) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "could not open the webcam (index 0). "
            "Check System Settings -> Privacy & Security -> Camera permission."
        )
    print_camera_info(cap)

    out_dir = RAW_DIR / subject / session
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== CANDID mode (natural snapshots) ===")
    print(f"subject: {subject}   session: {session}")
    print(f"one snapshot every {interval}s for {duration}s   sound: {'on' if sound else 'off'}")
    print("Press ESC to stop early.\n")

    counter = 0
    rows: list[list] = []
    start = time.time()
    last = -interval
    try:
        while True:
            elapsed = time.time() - start
            if elapsed > duration:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            cv2.imshow("Capture (CANDID)", overlay(frame, [
                f"elapsed: {elapsed:.1f}s / {duration}s",
                f"captured: {counter}",
                "ESC to quit",
            ]))
            if elapsed - last >= interval:
                if is_blurry(frame, blur_threshold):
                    last = elapsed  # do not retry the same blurry frame
                    continue
                counter += 1
                path = out_dir / f"candid_{counter:04d}.jpg"
                if save_face(frame, path):
                    rows.append([
                        str(path.relative_to(ROOT)),
                        subject, session, "candid", "",
                        datetime.now().isoformat(timespec="seconds"),
                    ])
                    last = elapsed
                    play_shutter_sound(sound)
                else:
                    counter -= 1
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        append_manifest(rows)
    print(f"\ncaptured {len(rows)} face images to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Webcam emotion data collection tool "
                    "(posed = key-driven labelling, candid = natural snapshots)"
    )
    ap.add_argument("--subject", required=True,
                    help="subject ID (required), must match user1..user99")
    ap.add_argument("--session", default=None,
                    help="label for this session; defaults to a timestamp")
    ap.add_argument("--mode", required=True, choices=["posed", "candid"],
                    help="capture mode: posed = key-driven, candid = natural")
    ap.add_argument("--burst", type=int, default=3,
                    help="frames per key press in posed mode (default 3)")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="seconds between candid snapshots (default 2.0)")
    ap.add_argument("--duration", type=float, default=60.0,
                    help="total candid duration in seconds (default 60)")
    ap.add_argument("--target", type=int, default=DEFAULT_TARGET_PER_CLASS,
                    help=f"per-class target in posed mode (default {DEFAULT_TARGET_PER_CLASS})")
    ap.add_argument("--countdown", type=float, default=0.0,
                    help="countdown seconds after key press; 0 = shoot immediately (default 0)")
    ap.add_argument("--blur-threshold", type=float,
                    default=BLUR_THRESHOLD_DEFAULT,
                    help=f"frames with Laplacian variance below this are skipped; "
                         f"0 disables the filter (default {BLUR_THRESHOLD_DEFAULT})")
    ap.add_argument("--no-sound", action="store_true",
                    help="disable shutter sound")
    ap.add_argument("--allow-any-subject", action="store_true",
                    help="allow subject IDs that do not match user1..userN (debug)")
    args = ap.parse_args()

    validate_subject(args.subject, args.allow_any_subject)

    sound = not args.no_sound
    session = args.session or datetime.now().strftime("s%Y%m%d_%H%M%S")
    ensure_manifest()
    if args.mode == "posed":
        posed_mode(args.subject, session, args.burst, args.target,
                   args.countdown, args.blur_threshold, sound)
    else:
        candid_mode(args.subject, session, args.interval, args.duration,
                    args.blur_threshold, sound)


if __name__ == "__main__":
    main()
