"""Webcam emotion data collection tool with English UI and class-balance helpers.

Two modes
---------
posed   Pick a class with keys 1-8 and auto-burst N frames; per-class
        progress is shown to keep the dataset balanced
candid  Snap one frame every --interval seconds, no label. For spontaneous
        expressions, e.g. while watching clips (protocol: README_capture.md)

Features
--------
- Asks for the participant's consent before the camera opens
- Saves the full camera frame and writes the face box to the manifest, so faces
  can be cut again with another detector; frames without a found face are kept
- One burst_id per key press (candid: per clip), so near-identical frames can be
  kept on one side of a train/test split
- Every frame is in the manifest as soon as it is saved
- Refuses a session folder that already exists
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
    python capture.py --subject user7 --mode posed
    python capture.py --subject user7 --mode posed --target 12 --countdown 3
    python capture.py --subject user7 --mode candid --duration 600 --no-sound
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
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

if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from shared.face_align import YuNetDetector  # noqa: E402  (the app's own detector)

MANIFEST_COLUMNS = [
    "filepath", "subject", "session", "mode", "capture_label", "timestamp",
    "burst_id",                              # frames of one key press
    "face_x", "face_y", "face_w", "face_h",  # pixels in the saved frame; empty = no face found
    "consent",                               # version of the text and when it was agreed to
    "annotator_1", "annotator_2",            # filled in by label_captures.py
]
# Tells full frames from the old face crops (0001.jpg); scripts/eval_loso.py relies on it.
FRAME_PREFIX = "frame_"

# Change the version whenever the text changes: the manifest records what was agreed to.
CONSENT_VERSION = "v1"
CONSENT_TEXT = """
================ CONSENT / 知情同意 (v1) ================
We record pictures of your face with this computer's camera to train and test
the emotion recognition model of a student project.
我们会用这台电脑的摄像头拍摄你的面部，用来训练和测试一个学生项目的表情识别模型。

- Saved: full camera pictures, including the background, under a code such as
  user7, never your name.
  保存的是完整画面（包括背景），只用代号（如 user7），不记录姓名。
- Seen by: the project members and two people who label the expressions. Copies
  are processed on the project's private Google Drive / Colab.
  项目成员和两位标注者会看到照片；训练时会放到项目私有的 Google Drive / Colab 上处理。
- Never published: your pictures. Public: the code, file names, capture times
  and expression labels, and accuracy figures. The trained model may be shared.
  照片不会公开。会公开的是代号、文件名、拍摄时间、表情标签和准确率；训练出的模型可能会分享。
- Voluntary: stop at any time without a reason. You can have your pictures and
  labels deleted later; models trained before that cannot forget them.
  完全自愿，随时可以停止。之后也可以要求删除照片和标签，但已经训练好的模型无法撤回。
- You are 18 or older. / 你已年满 18 岁。
=========================================================
"""
CONSENT_ANSWER = "I AGREE"

DEFAULT_TARGET_PER_CLASS = 15
BLUR_THRESHOLD_DEFAULT = 100.0
# After SPACE in candid mode: lets the last expression fade, and keeps two clips
# further apart than finetune.BURST_GAP_SECONDS, so they are separate bursts.
CLIP_GAP_SECONDS = 3.0
CAMERA_TIMEOUT = 5.0          # seconds without a picture before giving up
LOCK_TIMEOUT = 10.0
SUBJECT_PATTERN = re.compile(r"^user[1-9]\d*$")  # user1..user99
SESSION_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
SOUND_FILE_MAC = "/System/Library/Sounds/Tink.aiff"


if os.name == "nt":
    import msvcrt

    def _try_lock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(f):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)


@contextmanager
def manifest_lock():
    """Only one program at a time may change captures.csv (recording and two
    annotators can run side by side). The system frees the lock if one dies."""
    with MANIFEST.with_name("captures.lock").open("a+") as f:
        give_up = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                _try_lock(f)
                break
            except OSError:
                if time.monotonic() > give_up:
                    raise SystemExit(f"ERROR: another program keeps {MANIFEST.name} locked.") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(f)


def replace_file(path: Path, text: str) -> None:
    """Write the whole file or leave the old one as it was."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ERROR: cannot write {path} ({e}). Is it open in another program?") from e


def read_rows(path: Path, columns: list[str]) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"ERROR: {path} not found")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise SystemExit(f"ERROR: {path} has columns {reader.fieldnames}, expected {columns}")
        return list(reader)


def csv_text(rows: list[dict], columns: list[str], header: bool = True) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, columns, lineterminator="\n")
    if header:
        w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def update_manifest(change) -> None:
    """Replace the rows of captures.csv by change(rows), read again just before
    writing: a copy from earlier may lack what others wrote in the meantime."""
    with manifest_lock():
        rows = change(read_rows(MANIFEST, MANIFEST_COLUMNS))
        replace_file(MANIFEST, csv_text(rows, MANIFEST_COLUMNS))


def ensure_manifest() -> None:
    """Create the manifest, or stop if an older version of this tool wrote it."""
    if not MANIFEST.exists():
        with MANIFEST.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerow(MANIFEST_COLUMNS)
        return
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != MANIFEST_COLUMNS:
        raise SystemExit(f"ERROR: {MANIFEST} has other columns than this version writes. "
                         f"Rename it and run again.")


def append_manifest(rows: list[dict]) -> None:
    if not rows:
        return
    with manifest_lock():
        try:
            with MANIFEST.open("a", newline="", encoding="utf-8") as f:
                f.write(csv_text(rows, MANIFEST_COLUMNS, header=False))
        except OSError as e:
            raise SystemExit(f"ERROR: cannot write {MANIFEST} ({e}). Is it open in another program?") from e


def new_session_dir(subject: str, session: str) -> Path:
    """The folder for this session. An existing one is refused: file numbers
    start at 1 again and would overwrite its pictures."""
    if not SESSION_PATTERN.match(session):
        raise SystemExit(f"ERROR: session '{session}' may only contain letters, digits, _ and -")
    out_dir = RAW_DIR / subject / session
    if out_dir.exists():
        raise SystemExit(f"ERROR: {out_dir} already exists. Choose another --session "
                         f"(or leave it out to use the current time).")
    return out_dir


def ask_consent(ask=input) -> str:
    """Show the consent text; returns the manifest entry or stops."""
    print(CONSENT_TEXT)
    answer = ask(f"Participant: type {CONSENT_ANSWER} to continue / 同意请输入 {CONSENT_ANSWER}: ")
    if answer.strip().upper() != CONSENT_ANSWER:
        raise SystemExit("No consent, nothing was recorded.")
    return f"{CONSENT_VERSION} {datetime.now().isoformat(timespec='seconds')}"


_detector = None


def detect_largest_face(frame):
    """(x, y, w, h) of the largest face, or None."""
    global _detector
    if _detector is None:
        _detector = YuNetDetector()
    faces = _detector.detect(frame)
    if not faces:
        return None
    return max((f["bbox"] for f in faces), key=lambda b: b[2] * b[3])


class Camera:
    """The webcam. read() gives up when it delivers nothing for CAMERA_TIMEOUT
    seconds (unplugged, taken by another program)."""

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError(
                "could not open the webcam (index 0). "
                "Check System Settings -> Privacy & Security -> Camera permission."
            )
        self.last_ok = time.monotonic()
        self.release = self.cap.release
        print_camera_info(self.cap)

    def read(self):
        ok, frame = self.cap.read()
        now = time.monotonic()
        if ok:
            self.last_ok = now
        elif now - self.last_ok > CAMERA_TIMEOUT:
            raise SystemExit(f"ERROR: no picture from the camera for {CAMERA_TIMEOUT:.0f} s, stopped. "
                             f"Everything recorded so far is saved.")
        else:
            time.sleep(0.05)
        return ok, frame


class Recorder:
    """Writes the frames of one session. Each one is entered in the manifest at
    once: a picture without its consent and burst entry would be useless."""

    def __init__(self, subject: str, session: str, mode: str, consent: str):
        self.out_dir = new_session_dir(subject, session)
        self.out_dir.mkdir(parents=True)
        self.base = {"subject": subject, "session": session, "mode": mode, "consent": consent}
        self.rows: list[dict] = []
        self.counter = 0        # never goes back, so an undone number is not used again
        self.bursts = 0
        self.burst_id = ""

    def new_burst(self, prefix: str = "") -> None:
        self.bursts += 1
        self.burst_id = f"{self.base['subject']}/{self.base['session']}/{prefix}b{self.bursts:03d}"

    def save(self, frame, label: str = "") -> dict:
        """Save the whole frame, whether or not a face is found in it."""
        self.counter += 1
        path = self.out_dir / f"{FRAME_PREFIX}{self.counter:04d}.jpg"
        box = detect_largest_face(frame)
        if box is None:
            print(f"  {path.name}: no face found, kept anyway")
        row = {
            **dict.fromkeys(MANIFEST_COLUMNS, ""), **self.base,
            "filepath": path.relative_to(ROOT).as_posix(),
            "capture_label": label,
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "burst_id": self.burst_id,
            **dict(zip(("face_x", "face_y", "face_w", "face_h"), box or [""] * 4)),
        }
        try:
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"could not write {path}")
            append_manifest([row])
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.rows.append(row)
        return row

    def undo(self) -> list[dict]:
        """Delete the most recent burst: rows, then files."""
        if not self.rows:
            print("  (nothing to undo)")
            return []
        last = self.rows[-1]["burst_id"]
        gone = [r for r in self.rows if r["burst_id"] == last]
        names = {r["filepath"] for r in gone}
        update_manifest(lambda rows: [r for r in rows if r["filepath"] not in names])
        for r in gone:
            (ROOT / r["filepath"]).unlink(missing_ok=True)
        self.rows = [r for r in self.rows if r["burst_id"] != last]
        print(f"  undone: removed {len(gone)} images")
        return gone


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


def _capture_burst(cap, rec: Recorder, label, n, blur_threshold) -> list[dict]:
    """Capture n frames of one key press; skip blurry ones. Returns the new rows."""
    rec.new_burst()
    new = []
    attempts = 0
    while len(new) < n and attempts < n * 4:
        attempts += 1
        ok, frame = cap.read()
        if not ok:
            continue
        if is_blurry(frame, blur_threshold):
            print(f"  ! frame too blurry (laplacian < {blur_threshold}), skipping")
            time.sleep(0.1)
            continue
        new.append(rec.save(frame, label))
        time.sleep(0.25)
    return new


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


def posed_mode(subject: str, session: str, consent: str, burst: int, target: int,
               countdown_sec: float, blur_threshold: float,
               sound: bool) -> None:
    cap = Camera()

    rec = Recorder(subject, session, "posed", consent)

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
    class_counts: Counter = Counter()

    def shoot(label_idx: int) -> None:
        new = _capture_burst(cap, rec, CLASSES[label_idx], burst, blur_threshold)
        class_counts.update(r["capture_label"] for r in new)
        if new:
            play_shutter_sound(sound)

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
                    shoot(label_idx)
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
                class_counts.subtract(r["capture_label"] for r in rec.undo())
            elif key == ord(" ") or ord("1") <= key <= ord("8"):
                if key == ord(" "):
                    label_idx = target_idx
                else:
                    label_idx = key - ord("1")
                    target_idx = label_idx
                if countdown_sec > 0:
                    pending = (label_idx, time.time() + countdown_sec)
                else:
                    shoot(label_idx)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nsaved {len(rec.rows)} images to {rec.out_dir}")
    print_session_summary(class_counts, target, subject)


def candid_mode(subject: str, session: str, consent: str, interval: float,
                duration: float, blur_threshold: float, sound: bool) -> None:
    cap = Camera()

    rec = Recorder(subject, session, "candid", consent)

    print("\n=== CANDID mode (natural snapshots) ===")
    print(f"subject: {subject}   session: {session}")
    print(f"one snapshot every {interval}s for {duration}s   sound: {'on' if sound else 'off'}")
    print("Press SPACE at the start of every clip, also the first. ESC stops early.\n")

    start = time.time()
    last = -interval
    clip = 0                    # 0 = before the first clip
    rec.new_burst("c00-")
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
                f"clip {clip}   captured: {rec.counter}",
                "SPACE clip starts | ESC quit",
            ]))
            if elapsed - last >= interval:
                if is_blurry(frame, blur_threshold):
                    last = elapsed  # do not retry the same blurry frame
                    continue
                rec.save(frame)
                last = elapsed
                play_shutter_sound(sound)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                clip += 1
                rec.new_burst(f"c{clip:02d}-")
                last = elapsed + CLIP_GAP_SECONDS - interval
            elif key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"\ncaptured {len(rec.rows)} images to {rec.out_dir}")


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
    new_session_dir(args.subject, session)      # fail before anybody is asked anything
    consent = ask_consent()
    if args.mode == "posed":
        posed_mode(args.subject, session, consent, args.burst, args.target,
                   args.countdown, args.blur_threshold, sound)
    else:
        candid_mode(args.subject, session, consent, args.interval, args.duration,
                    args.blur_threshold, sound)


if __name__ == "__main__":
    main()
