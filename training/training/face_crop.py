"""One-shot MTCNN face cropper.

Reads every JPG under ../raw/ and writes a 224x224 face-cropped JPG to
../raw_face/ (mirroring the directory structure). If MTCNN finds no
face, falls back to center-crop + resize.

After running this, train with --face-crop to use the cropped images
instead of the originals.

Run once on Colab right after the bundle is extracted:
    python face_crop.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from dataset import PROJECT_ROOT

# Name of the crop rule below; stored in checkpoints as "crop_rule" so the app
# (backend/engine_fer.py) crops faces the same way at inference.
CROP_RULE = "facenet_margin20_224"
CROP_MARGIN = 20      # facenet margin, in pixels of the 224-px OUTPUT image
CROP_SIZE = 224


def facenet_crop_box(box, width, height, margin=CROP_MARGIN, size=CROP_SIZE):
    """The box facenet's extract_face() crops for an MTCNN box (x1,y1,x2,y2):
    each side grows by margin/2 output pixels, i.e. scaled by the box size,
    then clipped to the image. Kept in sync with backend/engine_fer.py."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "raw")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "raw_face")
    ap.add_argument("--image-size", type=int, default=CROP_SIZE)
    ap.add_argument("--margin", type=int, default=CROP_MARGIN,
                    help="MTCNN margin in pixels added around detected box")
    ap.add_argument("--force", action="store_true",
                    help="re-process even if output already exists")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(image_size=args.image_size, margin=args.margin,
                  post_process=False, select_largest=True, device=device)

    # Skip macOS AppleDouble sidecar files (._xxx.jpg are metadata, not real images)
    jpgs = sorted(p for p in args.raw_dir.rglob("*.jpg") if not p.name.startswith("._"))
    print(f"found {len(jpgs)} JPGs under {args.raw_dir}")

    n_face = n_fallback = n_skip = n_err = 0
    for jpg in tqdm(jpgs, desc="cropping"):
        rel = jpg.relative_to(args.raw_dir)
        out = args.out_dir / rel
        if out.exists() and not args.force:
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
            _center_crop_resize(img, args.image_size).save(out, "JPEG", quality=92)
            n_fallback += 1
        else:
            n_face += 1

    print(f"\n✓ done: {n_face} face crops  |  {n_fallback} center-crop fallbacks  "
          f"|  {n_skip} skipped (already exist)  |  {n_err} errors")
    print(f"output: {args.out_dir}")
    import json
    (args.out_dir / "crop_manifest.json").write_text(json.dumps({
        "crop_rule": CROP_RULE, "faces": n_face, "center_crop_fallbacks": n_fallback,
        "skipped_existing": n_skip, "errors": n_err}, indent=2))
    if n_fallback:
        print(f"⚠ {n_fallback} images had no detected face and were center-cropped")


if __name__ == "__main__":
    main()
