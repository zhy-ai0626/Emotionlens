"""Shared YuNet face detection and 5-point landmark alignment.

Used identically by training/training/face_crop.py and backend/engine_fer.py so
training and live inference see the exact same facial geometry.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

CROP_RULE_YUNET_ALIGN = "yunet_align5_224"
ALIGN_SIZE = 224

# Canonical 5-point 224x224 template matching cv2.FaceDetectorYN landmark order:
#   [right_eye(img-left), left_eye(img-right), nose, right_mouth, left_mouth]
ALIGN_REF_5PTS_224 = np.array([
    [78.0,  96.0],
    [146.0, 96.0],
    [112.0, 134.0],
    [84.0,  170.0],
    [140.0, 170.0],
], dtype=np.float32)


def default_yunet_path() -> Path:
    """Locate face_detection_yunet.onnx across local repo and Colab layouts."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "backend" / "assets" / "face_detection_yunet.onnx",
        here.parents[1] / "face_detection_yunet.onnx",
        Path("/content/backend/assets/face_detection_yunet.onnx"),
        Path("/content/face_detection_yunet.onnx"),
    ]
    env_p = os.getenv("EMO_YUNET_PATH")
    if env_p:
        candidates.insert(0, Path(env_p))
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def square_crop_face(
    img_bgr: np.ndarray,
    bbox_xywh=None,
    margin: float = 0.2,
    size: int = ALIGN_SIZE,
) -> np.ndarray:
    """Aspect-ratio-preserving square crop with reflect padding near borders.

    If bbox_xywh is None, center-crops the largest inscribed square of img_bgr.
    """
    H, W = img_bgr.shape[:2]
    if bbox_xywh is None:
        side = float(min(H, W))
        cx, cy = W / 2.0, H / 2.0
    else:
        x, y, w, h = [float(v) for v in bbox_xywh[:4]]
        cx = x + w / 2.0
        cy = y + h / 2.0
        side = max(w, h, 1.0) * (1.0 + margin)

    half = side / 2.0
    x1 = int(math.floor(cx - half))
    y1 = int(math.floor(cy - half))
    x2 = int(math.ceil(cx + half))
    y2 = int(math.ceil(cy + half))

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - W)
    pad_b = max(0, y2 - H)

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(W, x2)
    cy2 = min(H, y2)

    if cx2 <= cx1 or cy2 <= cy1:
        return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)

    patch = img_bgr[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        border = cv2.BORDER_REFLECT_101 if min(patch.shape[:2]) > 1 else cv2.BORDER_REPLICATE
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, border)

    interp = cv2.INTER_AREA if min(patch.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(patch, (size, size), interpolation=interp)


def align_face_5pt(
    img_bgr: np.ndarray,
    landmarks_5x2,
    bbox_xywh=None,
    size: int = ALIGN_SIZE,
) -> np.ndarray:
    """Warp face to canonical 5-point template via 4-DOF similarity transform.

    Falls back to square_crop_face if landmarks are invalid or degenerate.
    """
    if landmarks_5x2 is None:
        return square_crop_face(img_bgr, bbox_xywh, size=size)

    src = np.asarray(landmarks_5x2, dtype=np.float32).reshape(-1, 2)
    if src.shape != (5, 2) or not np.isfinite(src).all():
        return square_crop_face(img_bgr, bbox_xywh, size=size)

    eye_dist = float(np.linalg.norm(src[1] - src[0]))
    if eye_dist < 4.0:
        return square_crop_face(img_bgr, bbox_xywh, size=size)

    dst = ALIGN_REF_5PTS_224 * (float(size) / float(ALIGN_SIZE))
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None or not np.isfinite(M).all():
        return square_crop_face(img_bgr, bbox_xywh, size=size)

    scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
    if not (0.05 <= scale <= 20.0):
        return square_crop_face(img_bgr, bbox_xywh, size=size)

    return cv2.warpAffine(
        img_bgr,
        M,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class YuNetDetector:
    """Thin wrapper around OpenCV FaceDetectorYN (YuNet ONNX)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ):
        path = Path(model_path) if model_path is not None else default_yunet_path()
        if not path.is_file():
            raise FileNotFoundError(f"YuNet ONNX model not found: {path}")
        self.model_path = path
        self._det = cv2.FaceDetectorYN.create(
            str(path),
            "",
            (320, 320),
            float(score_threshold),
            float(nms_threshold),
            int(top_k),
        )

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """Detect faces in BGR image.

        Returns list of {"bbox": (x, y, w, h), "score": float, "landmarks": np.ndarray(5, 2)}
        sorted by score descending.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        H, W = frame_bgr.shape[:2]
        self._det.setInputSize((W, H))
        _, faces = self._det.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []

        out = []
        for row in faces:
            x, y, w, h = [float(v) for v in row[:4]]
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(W), x + w)
            y2 = min(float(H), y + h)
            cw = max(0.0, x2 - x1)
            ch = max(0.0, y2 - y1)
            if cw <= 1.0 or ch <= 1.0:
                continue
            lm = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            score = float(row[14])
            out.append({
                "bbox": (int(round(x1)), int(round(y1)), int(round(cw)), int(round(ch))),
                "score": score,
                "landmarks": lm,
            })
        out.sort(key=lambda d: d["score"], reverse=True)
        return out


def load_mtcnn(**kwargs):
    """facenet_pytorch.MTCNN(**kwargs), working on every PyTorch version.

    The package ships its weights in the pre-1.6 pickle format, which
    torch.load refuses by default since PyTorch 2.6 (weights_only=True), and
    MTCNN offers no way to pass the flag. Those files are part of the installed
    package, so they are trusted exactly as much as its code: the old default
    is restored for this one constructor call and nothing else. Checkpoints of
    this project are always loaded with weights_only=True.
    Raises ImportError when facenet-pytorch is not installed.
    """
    import functools
    from unittest import mock

    import torch
    from facenet_pytorch import MTCNN

    with mock.patch.object(torch, "load", functools.partial(torch.load, weights_only=False)):
        return MTCNN(**kwargs)
