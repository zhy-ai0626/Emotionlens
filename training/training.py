"""Training-only entry: train / eval / finetune / face_crop / predict.

A thin dispatcher over the scripts in training/. Use this if you only
care about the modelling pipeline and want to skip the data collection
menu in main.py.

Usage
-----
    python training.py <subcommand> [args...]

Subcommands
-----------
    train       Train the generic 7-class classifier.
                Example: python training.py train --epochs 30 --face-crop --tta

    eval        Re-evaluate a checkpoint on val/test splits.
                Example: python training.py eval --self-only

    finetune    Few-shot personalization on a target subject.
                Example: python training.py finetune --target user5 --lr 1e-4

    face_crop   One-shot MTCNN face cropper (writes raw_face/ mirror of raw/).
                Example: python training.py face_crop

    predict     Single-image prediction.
                Example: python training.py predict --image raw/user1/<sess>/0001.jpg

Pass --help after a subcommand to see its full argument list, e.g.
`python training.py train --help`.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAINING_DIR = ROOT / "training"

SUBCOMMANDS = {
    "train":     TRAINING_DIR / "train.py",
    "eval":      TRAINING_DIR / "eval.py",
    "finetune":  TRAINING_DIR / "finetune.py",
    "face_crop": TRAINING_DIR / "face_crop.py",
    "predict":   TRAINING_DIR / "inference.py",
}


def _print_help() -> None:
    print(__doc__)
    print("Available subcommands:", ", ".join(SUBCOMMANDS))


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "help"}:
        _print_help()
        return 0

    subcommand = sys.argv[1]
    if subcommand not in SUBCOMMANDS:
        print(f"unknown subcommand: {subcommand!r}", file=sys.stderr)
        _print_help()
        return 2

    target = SUBCOMMANDS[subcommand]
    if not target.exists():
        print(f"ERROR: {target} not found - project layout is broken",
              file=sys.stderr)
        return 1

    # All training/*.py scripts import sibling modules (dataset, model, train)
    # using project-relative imports, so we MUST run them with cwd=training/
    # so that `from dataset import ...` resolves.
    cmd = [sys.executable, target.name, *sys.argv[2:]]
    print(f"[training.py] running: cd {TRAINING_DIR.name} && {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=TRAINING_DIR, env=os.environ)


if __name__ == "__main__":
    sys.exit(main())
