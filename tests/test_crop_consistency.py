"""Training crops (training/face_crop.py) vs serving crops (backend engine).

Each checkpoint records the crop rule it was trained with ("crop_rule"); the
engine crops with that rule. These tests make sure the engine's
implementation of the facenet rule reproduces what training actually saw.
"""
import glob
import importlib
import sys

import numpy as np
import pytest

from backend.config import CROP_RULE_FACENET, CROP_RULE_LEGACY, IMG_SIZE
from conftest import ROOT

pytest.importorskip("facenet_pytorch")
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from backend.engine_fer import crop_rect, load_checkpoint  # noqa: E402
from shared.face_align import load_mtcnn  # noqa: E402

SAMPLES = sorted(glob.glob(str(ROOT / "training/raw/user5/*/*.jpg")))[:10]


def _face_crop_module():
    sys.path.insert(0, str(ROOT / "training" / "training"))
    try:
        return importlib.import_module("face_crop")
    finally:
        sys.path.pop(0)


def test_training_rule_name_matches_backend():
    assert _face_crop_module().CROP_RULE == CROP_RULE_FACENET


@pytest.mark.parametrize("box", [(100.3, 80.7, 260.2, 270.9), (0.0, 5.0, 90.0, 120.0),
                                 (500.0, 300.0, 639.0, 479.0)])
def test_backend_box_formula_matches_face_crop(box):
    fc = _face_crop_module()
    assert crop_rect(box, 640, 480, CROP_RULE_FACENET) == fc.facenet_crop_box(box, 640, 480)


def _frame(path):
    img = cv2.imread(path)
    frame = np.full((480, 640, 3), 200, np.uint8)
    h, w = img.shape[:2]; s = min(320 / h, 320 / w)
    f = cv2.resize(img, (int(w * s), int(h * s)))
    frame[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
    return frame


@pytest.mark.skipif(not SAMPLES, reason="needs training/raw (not in git)")
def test_serving_crop_matches_facenet_extract_face():
    from PIL import Image
    from facenet_pytorch.models.utils.detect_face import extract_face

    mtcnn = load_mtcnn(keep_all=False, post_process=False, device="cpu")
    diffs = {CROP_RULE_FACENET: [], CROP_RULE_LEGACY: []}
    for p in SAMPLES:
        frame = _frame(p)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = mtcnn.detect(Image.fromarray(rgb))
        if boxes is None:
            continue
        train = extract_face(Image.fromarray(rgb), boxes[0], image_size=IMG_SIZE, margin=20)
        train = train.permute(1, 2, 0).numpy().astype(np.float32)
        H, W = frame.shape[:2]
        for rule in diffs:
            x1, y1, x2, y2 = crop_rect(boxes[0].tolist(), W, H, rule)
            serve = cv2.resize(rgb[y1:y2, x1:x2], (IMG_SIZE, IMG_SIZE)).astype(np.float32)
            diffs[rule].append(np.abs(train - serve).mean())
    assert diffs[CROP_RULE_FACENET], "no face detected in samples"
    # Same crop → only resampling noise (measured ≈ 0.35 grey levels);
    # the legacy rule is a different framing (measured ≈ 20).
    assert np.mean(diffs[CROP_RULE_FACENET]) < 4.0
    assert np.mean(diffs[CROP_RULE_LEGACY]) > 10.0


def test_old_checkpoint_keeps_legacy_rule_and_config_calibration(tmp_path):
    from backend.config import LOGIT_BIAS, SOFTMAX_TEMPERATURE
    import torchvision.models as tvm
    m = tvm.resnet18(weights=None); m.fc = torch.nn.Linear(512, 7)
    torch.save({"model_state": m.state_dict()}, tmp_path / "old.pt")
    _, meta = load_checkpoint(tmp_path / "old.pt", "cpu")
    assert meta["crop_rule"] == CROP_RULE_LEGACY
    assert meta["calibration"] == {"temperature": SOFTMAX_TEMPERATURE, "bias": list(LOGIT_BIAS)}

    torch.save({"model_state": m.state_dict(), "crop_rule": CROP_RULE_FACENET,
                "calibration": {"temperature": 1.3, "bias": [0.0] * 7}}, tmp_path / "new.pt")
    _, meta = load_checkpoint(tmp_path / "new.pt", "cpu")
    assert meta["crop_rule"] == CROP_RULE_FACENET and meta["calibration"]["temperature"] == 1.3


def test_app_starts_when_mtcnn_cannot_load(monkeypatch):
    """A broken facenet-pytorch must not stop the app: only v1/v2 need it."""
    import backend.engine_fer as ef
    if not (ROOT / "final_outputs" / "best.pt").exists():
        pytest.skip("needs final_outputs/best.pt")

    def broken(**_):
        raise RuntimeError("cannot load weights")
    monkeypatch.setattr(ef, "load_mtcnn", broken)
    monkeypatch.setattr(ef, "MODEL_REGISTRY", {"best_v1": ef.MODEL_REGISTRY["best_v1"]})
    engine = ef.EngineFER()
    assert engine.detector is None and engine.yunet is not None
    assert engine.detect_and_classify(np.zeros((480, 640, 3), np.uint8)) == ([], [])
