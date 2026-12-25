"""Run the trained classifier on a single image."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from dataset import CLASSES
from model import build_model


def load_checkpoint(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone = ckpt.get("backbone", "resnet18")
    model = build_model(num_classes=len(CLASSES), pretrained=False,
                        backbone=backbone).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    img_size = int(ckpt.get("img_size", 224))
    calib = ckpt.get("calibration") or {"temperature": 1.0, "bias": [0.0] * len(CLASSES)}
    return model, img_size, calib


def predict(model, img_path: Path, img_size: int, device, tta: bool = False, calibration=None):
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(x, dims=[-1])))
        if calibration:
            b = torch.tensor(calibration.get("bias", [0.0] * len(CLASSES)),
                             dtype=logits.dtype, device=device)
            T = float(calibration.get("temperature", 1.0))
            logits = (logits + b) / T
        probs = F.softmax(logits, dim=1)
    return probs.cpu()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--ckpt", type=Path,
                    default=Path(__file__).resolve().parent / "checkpoints" / "best.pt")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    device = torch.device(args.device)

    if not args.ckpt.exists():
        raise FileNotFoundError(f"{args.ckpt} not found. Run train.py first.")
    if not args.image.exists():
        raise FileNotFoundError(f"{args.image} not found")

    model, img_size, calib = load_checkpoint(args.ckpt, device)
    probs = predict(model, args.image, img_size, device, tta=args.tta, calibration=calib)

    top_idx = torch.topk(probs, k=min(args.topk, len(CLASSES))).indices.tolist()
    print(f"image: {args.image}{' (TTA)' if args.tta else ''}")
    print(f"top-1: {CLASSES[top_idx[0]]}  ({probs[top_idx[0]].item():.3f})")
    print(f"top-{args.topk}:")
    for i in top_idx:
        print(f"  {CLASSES[i]:>10s}  {probs[i].item():.3f}")


if __name__ == "__main__":
    main()
