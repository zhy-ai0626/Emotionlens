# capture.py

Webcam emotion data collection tool. Used to grow the self-captured
dataset under `raw/`.

## Usage

```
python capture.py --subject userN --mode {posed,candid} [args...]
```

Pass `--help` for the full argparse list.

## Two modes

| Mode     | What it does |
|----------|-------------|
| `posed`  | Press keys 1-8 to label each burst of frames with one of the 8 FERPlus classes. Live per-class counter shown on the webcam window so you can balance the set. |
| `candid` | Snap one frame every `--interval` seconds, unlabeled. Useful for natural in-the-wild expressions. |

## Prerequisites

```
pip install -r requirements.txt   # only needs opencv-python
```

On macOS, grant webcam access:
**System Settings -> Privacy & Security -> Camera**.

## Output

JPGs are written to:

```
raw/<subject>/<session>/<NNNN>.jpg
```

`session` defaults to a timestamp like `s20260622_143012`.

For each saved frame, a row is appended to `captures.csv` at the project
root with columns:

```
filepath, subject, session, mode, capture_label, timestamp
```

On exit a per-class summary is printed, flagging missing or
under-collected classes so the next session can target the gaps.

## Subject ID rule

Subjects must match `^user[1-9]\d*$` (lowercase `user` + number).
Pass `--allow-any-subject` to bypass the check (debug use only).

## Common commands

```
# Posed: target 15 frames per class, with a 3-second countdown
python capture.py --subject user1 --mode posed --target 15 --countdown 3

# Candid: snap every 2s for 30s total
python capture.py --subject user2 --mode candid --interval 2 --duration 30
```

## Notes

- The Haar cascade face detector is bundled with OpenCV; no extra download.
- Blurry frames (Laplacian variance below `--blur-threshold`, default 100)
  are dropped automatically.
- Press `u` during posed mode to undo the most recent burst.
