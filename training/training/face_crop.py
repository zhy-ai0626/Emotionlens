"""One-shot face cropper / aligner for self-captured images.

Supports two detectors:
  * yunet (default, v3): YuNet + 5-point similarity alignment -> raw_face_align/
    Uses shared.face_align so training and backend inference match identically.
  * mtcnn (legacy, v2): MTCNN extract_face -> raw_face/

Usage:
    python face_crop.py                       # YuNet 5-pt alignment -> ../raw_face_align
    python face_crop.py --detector mtcnn      # Legacy MTCNN -> ../raw_face
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from dataset import PROJECT_ROOT

# Ensure repo root (or /content on Colab) is importable for shared.*
for _cand in (PROJECT_ROOT.parent, PROJECT_ROOT):
    if (_cand / "shared").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from shared.face_align import (  # noqa: E402
    ALIGN_SIZE,
    CROP_RULE_YUNET_ALIGN,
    YuNetDetector,
    align_face_5pt,
    square_crop_face,
)

# Legacy MTCNN rule name; kept here so tests/test_crop_consistency.py stays green.
CROP_RULE = "facenet_margin20_224"
CROP_MARGIN = 20
CROP_SIZE = 224


def facenet_crop_box(box, width, height, margin=CROP_MARGIN, size=CROP_SIZE):
    """The box facenet's extract_face() crops for an MTCNN box (x1,y1,x2,y2)."""
    x1, y1, x2, y2 = box
    mx = margin * (x2 - x1) / (size - margin)
    my = margin * (y2 - y1) / (size - margin)
    return (int(max(x1 - mx / 2, 0)), int(max(y1 - my / 2, 0)),
            int(min(x2 + mx / 2, width)), int(min(y2 + my / 2, height)))


def _center_crop_resize(img: Image.Image, size: int = 224) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR)


def _run_yunet(jpgs: list[Path], raw_dir: Path, out_dir: Path, size: int, force: bool, yunet_path: Path | None):
    import cv2

    detector = YuNetDetector(model_path=yunet_path)
    n_face = n_fallback = n_skip = n_err = 0
    for jpg in tqdm(jpgs, desc="aligning (yunet)"):
        rel = jpg.relative_to(raw_dir)
        out = out_dir / rel
        if out.exists() and not force:
            n_skip += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)

        img_bgr = cv2.imread(str(jpg))
        if img_bgr is None:
            print(f"  ! open failed {jpg}")
            n_err += 1
            continue

        faces = detector.detect(img_bgr)
        if faces:
            best = max(faces, key=lambda d: d["bbox"][2] * d["bbox"][3])
            aligned = align_face_5pt(img_bgr, best["landmarks"], best["bbox"], size=size)
            n_face += 1
        else:
            aligned = square_crop_face(img_bgr, None, size=size)
            n_fallback += 1

        cv2.imwrite(str(out), aligned, [cv2.IMWRITE_JPEG_QUALITY, 95])

    manifest = {
        "crop_rule": CROP_RULE_YUNET_ALIGN,
        "detector": "yunet",
        "img_size": size,
        "faces": n_face,
        "center_crop_fallbacks": n_fallback,
        "skipped_existing": n_skip,
        "errors": n_err,
    }
    return n_face, n_fallback, n_skip, n_err, manifest


def _run_mtcnn(jpgs: list[Path], raw_dir: Path, out_dir: Path, size: int, margin: int, force: bool, device_arg: str | None):
    import torch
    from facenet_pytorch import MTCNN

    if device_arg:
        device = torch.device(device_arg)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    mtcnn = MTCNN(image_size=size, margin=margin,
                  post_process=False, select_largest=True, device=device)

    n_face = n_fallback = n_skip = n_err = 0
    for jpg in tqdm(jpgs, desc="cropping (mtcnn)"):
        rel = jpg.relative_to(raw_dir)
        out = out_dir / rel
        if out.exists() and not force:
            n_skip += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)

        try:
            img = Image.open(jpg).convert("RGB")
        except Exception as e:
            print(f"  ! open failed {jpg}: {e}")
            n_err += 1
            continue

        try:
            cropped = mtcnn(img, save_path=str(out))
        except Exception as e:
            print(f"  ! mtcnn failed {jpg}: {e}; using center crop")
            cropped = None

        if cropped is None:
            _center_crop_resize(img, size).save(out, "JPEG", quality=92)
            n_fallback += 1
        else:
            n_face += 1

    manifest = {
        "crop_rule": CROP_RULE,
        "detector": "mtcnn",
        "img_size": size,
        "faces": n_face,
        "center_crop_fallbacks": n_fallback,
        "skipped_existing": n_skip,
        "errors": n_err,
    }
    return n_face, n_fallback, n_skip, n_err, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["yunet", "mtcnn"], default="yunet")
    ap.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "raw")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: ../raw_face_align for yunet, ../raw_face for mtcnn")
    ap.add_argument("--yunet-model", type=Path, default=None)
    ap.add_argument("--image-size", type=int, default=ALIGN_SIZE)
    ap.add_argument("--margin", type=int, default=CROP_MARGIN,
                    help="MTCNN margin in pixels (mtcnn mode only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = PROJECT_ROOT / ("raw_face_align" if args.detector == "yunet" else "raw_face")

    jpgs = sorted(p for p in args.raw_dir.rglob("*.jpg") if not p.name.startswith("._"))
    print(f"detector: {args.detector}  found {len(jpgs)} JPGs under {args.raw_dir}")

    if args.detector == "yunet":
        n_face, n_fallback, n_skip, n_err, manifest = _run_yunet(
            jpgs, args.raw_dir, args.out_dir, args.image_size, args.force, args.yunet_model
        )
    else:
        n_face, n_fallback, n_skip, n_err, manifest = _run_mtcnn(
            jpgs, args.raw_dir, args.out_dir, args.image_size, args.margin, args.force, args.device
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "crop_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n✓ done ({manifest['crop_rule']}): {n_face} face crops  |  "
          f"{n_fallback} fallbacks  |  {n_skip} skipped  |  {n_err} errors")
    print(f"output: {args.out_dir}")
    if n_fallback:
        print(f"⚠ {n_fallback} images had no detected face and used square center crop")


if __name__ == "__main__":
    main()
