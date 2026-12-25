"""The extra webcam temperature: honest confidence, unchanged winners."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

import backend.engine_fer as fer  # noqa: E402
from backend.config import (  # noqa: E402
    EMO_CLASSES, MODEL_REGISTRY, UNCERTAIN_CONF_THRESH, UNCERTAIN_CONF_THRESH_PLAIN, WEBCAM_TEMPERATURE,
)
from backend.engine_fer import EngineFER, FaceTracker, NeutralCalibrator, soften  # noqa: E402

BOX = (50, 50, 200, 200)


def engine(faces, **webcam_t):
    e = EngineFER.__new__(EngineFER)                # no weights needed
    e.webcam_t = webcam_t
    e.detect_and_classify = lambda *a, **k: ([b for b, _ in faces], [z for _, z in faces])
    return e


def read(e, key, calib=None, frames=5):
    tracker = FaceTracker()
    for i in range(frames):
        out = e.process_frame(None, tracker, key, calib, ts=1000.0 + i / 10)
    return out[0]


def test_soften_keeps_the_order_and_lowers_the_top():
    for z in np.random.default_rng(0).normal(0, 3, (200, 7)):
        p, q = soften(z, 1.0), soften(z, WEBCAM_TEMPERATURE)
        assert (np.argsort(p) == np.argsort(q)).all()
        assert q.max() < p.max() and abs(q.sum() - 1) < 1e-6


def test_general_model_is_softened_and_personalized_is_not():
    z = np.array([0, 4.0, 1, 0, 0, 0, 0], dtype=np.float32)
    e = engine([(BOX, z)], best=2.0, user1=1.0)
    general, personal, unknown = (read(e, k) for k in ("best", "user1", "other"))
    assert general["dominant"] == personal["dominant"] == "happiness"
    assert general["conf"] == pytest.approx(soften(z, 2.0).max(), abs=1e-5)
    assert personal["conf"] == unknown["conf"] == pytest.approx(soften(z, 1.0).max(), abs=1e-5)
    assert general["conf"] == general["probs"]["happiness"]


def test_resting_face_correction_picks_the_same_emotion_at_any_temperature():
    rng = np.random.default_rng(1)
    for _ in range(50):
        calib = NeutralCalibrator()
        z, calib.offset = rng.normal(0, 2, 7).astype(np.float32), rng.uniform(0, 2.5, 7).astype(np.float32)
        calib.step, calib.applies_to = (lambda *a: None), (lambda tid: True)
        e = engine([(BOX, z)], best=2.0, user1=1.0)
        a, b = read(e, "best", calib), read(e, "user1", calib)
        assert a["dominant"] == b["dominant"] == EMO_CLASSES[int(np.argmax(z - calib.offset))]


def test_uncertain_uses_the_softened_confidence():
    z = np.log(np.array([.5, .3, .1, .025, .025, .025, .025], dtype=np.float32))
    e = engine([(BOX, z)], best=2.0, user1=1.0)
    assert read(e, "best")["conf"] < UNCERTAIN_CONF_THRESH < read(e, "user1")["conf"]
    assert read(e, "best")["uncertain"] and not read(e, "user1")["uncertain"]


def test_models_that_are_not_softened_keep_the_stricter_limit():
    p = np.array([.4, .3, .1, .05, .05, .05, .05], dtype=np.float32)
    assert UNCERTAIN_CONF_THRESH < 0.4 < UNCERTAIN_CONF_THRESH_PLAIN
    plain = read(engine([(BOX, np.log(p))], user1=1.0), "user1")
    softened = read(engine([(BOX, 2 * np.log(p))], best=2.0), "best")
    assert plain["conf"] == pytest.approx(0.4, abs=1e-4) and softened["conf"] == pytest.approx(0.4, abs=1e-4)
    assert plain["uncertain"] and not softened["uncertain"]


def test_model_compare_shows_the_same_confidence_as_the_live_view(monkeypatch):
    z = np.array([[0, 4.0, 1, 0, 0, 0, 0]], dtype=np.float32)
    monkeypatch.setattr(fer, "predict_logits", lambda *a, **k: z)
    e = engine([], best=2.0, user1=1.0)
    meta = {"crop_rule": "fixed_margin20", "img_size": 224, "calibration": None}
    e._loaded, e._meta = {"best": None, "user1": None}, {"best": meta, "user1": meta}
    e._labels, e.yunet, e.device = {}, None, "cpu"
    out = e.compare_face(np.zeros((480, 640, 3), np.uint8), BOX, ["best", "user1"], use_tta=False)
    assert out["best"]["conf"] == pytest.approx(soften(z[0], 2.0).max())
    assert out["user1"]["conf"] == pytest.approx(soften(z[0], 1.0).max())


def test_only_general_models_carry_the_temperature():
    for key, cfg in MODEL_REGISTRY.items():
        t = cfg.get("webcam_temperature", 1.0)
        general_enet_or_dino = cfg["architecture"].startswith("timm:") and not key.startswith("user")
        assert t == (WEBCAM_TEMPERATURE if general_enet_or_dino else 1.0), key
