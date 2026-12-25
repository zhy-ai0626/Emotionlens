"""Tests for shared/face_align.py (YuNet 5-point alignment & fallback)."""
import glob

import numpy as np
import pytest

from conftest import ROOT

cv2 = pytest.importorskip("cv2")

from shared.face_align import (  # noqa: E402
    ALIGN_REF_5PTS_224,
    YuNetDetector,
    align_face_5pt,
    default_yunet_path,
    square_crop_face,
)


def test_align_face_5pt_recovers_rotated_template():
    # Paint bright markers at rotated landmark positions on a canvas
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    theta = np.deg2rad(18.0)
    scale = 1.35
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    shift = np.array([220.0, 140.0], dtype=np.float32)
    src_pts = ((ALIGN_REF_5PTS_224 - np.array([112.0, 112.0], dtype=np.float32)) @ R.T) * scale + shift

    for pt in src_pts:
        cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), 4, (255, 255, 255), -1)

    aligned = align_face_5pt(canvas, src_pts, size=224)
    assert aligned.shape == (224, 224, 3)
    # After similarity alignment, markers should land on ALIGN_REF_5PTS_224
    for rx, ry in ALIGN_REF_5PTS_224:
        patch = aligned[int(ry) - 3:int(ry) + 4, int(rx) - 3:int(rx) + 4]
        assert patch.max() > 180


def test_align_face_5pt_falls_back_on_degenerate_landmarks():
    img = np.full((300, 400, 3), 120, dtype=np.uint8)
    out = align_face_5pt(img, np.zeros((5, 2), dtype=np.float32), bbox_xywh=(50, 40, 100, 140), size=224)
    assert out.shape == (224, 224, 3)
    sq = square_crop_face(img, (50, 40, 100, 140), size=224)
    assert sq.shape == (224, 224, 3)


def test_yunet_detector_on_sample_photo():
    samples = sorted(p for p in glob.glob(str(ROOT / "training/raw/user5/*/*.jpg")) if "/._" not in p)
    if not samples:
        pytest.skip("needs training/raw/user5 sample images")
    det = YuNetDetector(default_yunet_path())
    img = cv2.imread(samples[0])
    faces = det.detect(img)
    assert len(faces) >= 1
    assert faces[0]["landmarks"].shape == (5, 2)
    aligned = align_face_5pt(img, faces[0]["landmarks"], faces[0]["bbox"], size=224)
    assert aligned.shape == (224, 224, 3)
