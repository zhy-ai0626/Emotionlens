"""Integration: HTTP endpoints + WebSocket protocol against the real app.

Loads the real models and YuNet (no facenet_pytorch required).
"""
import json
import struct
import time

import numpy as np
import pytest

from conftest import ROOT

cv2 = pytest.importorskip("cv2")
_HAS_V7 = (ROOT / "final_outputs" / "v7_kd" / "best.pt").exists()
_HAS_V2 = (ROOT / "final_outputs" / "v2" / "best.pt").exists()
if not (_HAS_V7 or _HAS_V2):
    pytest.skip("model weights not present (final_outputs/*.pt)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import (  # noqa: E402
    CROP_RULE_FACENET as CROP_RULE,
    CROP_RULE_LEGACY,
    CROP_RULE_YUNET_ALIGN,
    EMO_CLASSES,
    LENS_DEFS,
    MODEL_REGISTRY,
    NEUTRAL_CALIB_SECONDS,
    UNCERTAIN_CONF_THRESH,
    WEBCAM_TEMPERATURE,
)
from backend.server import LENS_CLASSES, app, engine  # noqa: E402

client = TestClient(app)


def _jpeg(color=200):
    frame = np.full((480, 640, 3), color, np.uint8)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def _frame_msg(jpeg):
    return struct.pack("<d", time.time()) + jpeg


def test_config_endpoint():
    cfg = client.get("/config").json()
    assert cfg["emotions"] == EMO_CLASSES
    assert set(LENS_CLASSES) | {"m0"} <= set(cfg["lenses"]) == set(LENS_DEFS)
    assert cfg["uncertain_below"] == UNCERTAIN_CONF_THRESH


def test_engine_takes_the_webcam_temperature_from_the_registry():
    assert engine.webcam_t == {k: c.get("webcam_temperature", 1.0) for k, c in MODEL_REGISTRY.items()}
    if _HAS_V7:
        assert engine.webcam_t["best"] == WEBCAM_TEMPERATURE > 1 == engine.webcam_t["user1"]


def test_frontend_is_served_with_no_cache():
    r = client.get("/frontend/index.html")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert '<script type="module" src="main.js">' in r.text
    assert client.get("/frontend/main.js").headers["cache-control"] == "no-cache"


def test_models_endpoint():
    data = client.get("/models").json()
    assert data["active"] == "best"
    assert all(m["available"] for m in data["models"])


def test_registry_serves_active_best_and_keeps_legacy_for_comparison():
    keys = {m["key"]: m for m in client.get("/models").json()["models"]}
    assert all(keys[k]["available"] for k in keys)
    if _HAS_V7:
        for k in ["best"] + [f"user{i}" for i in range(1, 7)]:
            assert engine._meta[k]["crop_rule"] == CROP_RULE_YUNET_ALIGN, k
            assert engine._meta[k]["calibration"]["temperature"] != 1.5, k
        if "best_v2" in engine._meta:
            assert engine._meta["best_v2"]["crop_rule"] == CROP_RULE
    else:
        for k in ["best"] + [f"user{i}" for i in range(1, 7)]:
            assert engine._meta[k]["crop_rule"] == CROP_RULE, k
            assert engine._meta[k]["calibration"]["temperature"] != 1.5, k
    # the old v1 model keeps its legacy crop and hand-set bias
    assert engine._meta["best_v1"]["crop_rule"] == CROP_RULE_LEGACY


def test_set_model_rejects_paths_and_accepts_registry_keys():
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "set_model", "key": "../final_outputs/best.pt"}))
        assert ws.receive_json()["type"] == "model_error"
        ws.send_text(json.dumps({"type": "set_model", "key": "user2"}))
        msg = ws.receive_json()
        if msg["type"] == "neutral_calib":
            msg = ws.receive_json()
        assert msg == {"type": "model_changed", "key": "user2", "label": "Personalized · user2"}


def test_every_frame_gets_exactly_one_reply():
    with client.websocket_connect("/ws") as ws:
        n = 8
        for _ in range(n):
            ws.send_bytes(_frame_msg(_jpeg()))
        ws.send_bytes(struct.pack("<d", 1.0) + b"not a jpeg")
        replies = [ws.receive_json() for _ in range(n + 1)]
        kinds = [r["type"] for r in replies]
        assert set(kinds) <= {"result", "dropped"} and "result" in kinds
        res = next(r for r in replies if r["type"] == "result")
        assert res["faces"] == [] and res["model_key"] == "best" and res["frame_width"] == 640


def test_legacy_text_frame_still_works():
    import base64
    with client.websocket_connect("/ws") as ws:
        url = "data:image/jpeg;base64," + base64.b64encode(_jpeg()).decode()
        ws.send_text(json.dumps({"type": "frame", "ts": 123.0, "data": url}))
        msg = ws.receive_json()
        assert msg["type"] == "result" and msg["ts"] == 123.0


def test_m3_timeline_is_delta_encoded():
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "set_mode", "mode": "m3"}))
        ws.send_bytes(_frame_msg(_jpeg()))
        out = ws.receive_json()["mode_output"]
        assert out["timeline"].get("$delta") == 1


def test_real_face_ws_inference_and_neutral_calibration():
    imgs = sorted(
        p for p in (ROOT / "training" / "raw" / "user5").rglob("*.jpg")
        if not p.name.startswith("._")
    )
    if not imgs:
        pytest.skip("no sample face image under training/raw/user5")
    face_img = cv2.imread(str(imgs[0]))
    canvas = np.full((480, 640, 3), 200, np.uint8)
    h, w = face_img.shape[:2]
    s = min(320 / h, 320 / w)
    f = cv2.resize(face_img, (int(w * s), int(h * s)))
    canvas[80:80 + f.shape[0], 160:160 + f.shape[1]] = f
    jpeg = cv2.imencode(".jpg", canvas)[1].tobytes()

    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "calibrate_neutral", "action": "start"}))
        calib_msg = ws.receive_json()
        assert calib_msg["type"] == "neutral_calib" and calib_msg["status"] == "collecting"

        last_res = None
        last_calib = calib_msg
        deadline = time.time() + NEUTRAL_CALIB_SECONDS + 5
        while last_calib["status"] == "collecting" and time.time() < deadline:
            ws.send_bytes(_frame_msg(jpeg))
            while True:
                msg = ws.receive_json()
                if msg["type"] == "neutral_calib":
                    last_calib = msg
                elif msg["type"] == "result":
                    last_res = msg
                    break

        assert last_res is not None
        assert last_res["model_key"] == "best"
        assert len(last_res["faces"]) >= 1
        face0 = last_res["faces"][0]
        assert face0["dominant"] in EMO_CLASSES
        assert 0.0 <= face0["conf"] <= 1.0
        assert isinstance(face0["uncertain"], bool)
        assert abs(sum(face0["probs"].values()) - 1.0) < 1e-3
        assert last_calib["status"] == "active" and last_calib["samples"] >= 5

        # Cancelling a second attempt keeps the finished baseline.
        for action, status in (("start", "collecting"), ("cancel", "active")):
            ws.send_text(json.dumps({"type": "calibrate_neutral", "action": action}))
            assert ws.receive_json()["status"] == status

        ws.send_text(json.dumps({"type": "calibrate_neutral", "action": "clear"}))
        cleared = ws.receive_json()
        assert cleared["type"] == "neutral_calib" and cleared["status"] == "idle"


def _calib(ws, action):
    ws.send_text(json.dumps({"type": "calibrate_neutral", "action": action}))
    return ws.receive_json()


@pytest.mark.parametrize("mode", ["m1", "m4", "m6"])
def test_baseline_cannot_change_while_a_session_records(mode):
    control = {"type": "control", "mode": mode, "duration": 60}
    with client.websocket_connect("/ws") as ws:
        assert _calib(ws, "start")["status"] == "collecting"
        ws.send_text(json.dumps({**control, "action": "start"}))     # stops the collection
        msg = ws.receive_json()
        assert (msg["status"], msg["error"]) == ("idle", "interrupted")
        ws.send_text(json.dumps({"type": "set_mode", "mode": "m3"}))  # also from another view
        for action in ("start", "clear"):
            msg = _calib(ws, action)
            assert (msg["status"], msg["error"]) == ("idle", "recording")
        ws.send_text(json.dumps({**control, "action": "reset"}))
        assert _calib(ws, "start")["status"] == "collecting"


def test_switching_model_stops_the_collection():
    with client.websocket_connect("/ws") as ws:
        assert _calib(ws, "start")["status"] == "collecting"
        ws.send_text(json.dumps({"type": "set_model", "key": "user2"}))
        assert ws.receive_json()["status"] == "idle"
        assert ws.receive_json()["type"] == "model_changed"


@pytest.mark.parametrize("mode", ["m1", "m6"])
def test_camera_off_finishes_manual_session_and_allows_reset_without_frames(mode):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "set_mode", "mode": mode})
        ws.send_json({"type": "control", "action": "start"})
        ws.send_bytes(_frame_msg(_jpeg()))
        assert ws.receive_json()["mode_output"]["state"] == "running"
        ws.send_json({"type": "camera_off"})
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot" and snapshot["mode"] == mode
        assert snapshot["mode_output"]["state"] == "done"
        ws.send_json({"type": "control", "action": "reset"})
        assert ws.receive_json()["mode_output"]["state"] == "idle"


def test_camera_off_preserves_timeline_and_clears_face_and_calibration(monkeypatch):
    seen = []

    def detect(img, tracker, *args, **kwargs):
        seen.append(tracker)
        return [{"track_id": 1, "probs": {"happiness": 1.0}, "dominant": "happiness"}]

    monkeypatch.setattr(engine, "process_frame", detect)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "set_mode", "mode": "m3"})
        ws.send_bytes(_frame_msg(_jpeg()))
        assert ws.receive_json()["mode_output"]["timeline"]["len"] == 1
        assert _calib(ws, "start")["status"] == "collecting"
        ws.send_json({"type": "camera_off"})
        assert ws.receive_json()["status"] == "idle"
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot"
        out = snapshot["mode_output"]
        assert out["timeline"]["len"] == 1
        assert not any(out["probs"].values()) and out["distribution"]["happiness"] == 1
        ws.send_bytes(_frame_msg(_jpeg()))
        assert ws.receive_json()["type"] == "result"
        assert seen[0] is not seen[1]


def test_inference_failure_releases_frame_slot(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("test inference error")

    with client.websocket_connect("/ws") as ws:
        with monkeypatch.context() as m:
            m.setattr(engine, "process_frame", fail)
            ws.send_bytes(struct.pack("<d", 42.) + _jpeg())
            # A second ack prevents a hang if the error path silently drops 42.
            ws.send_bytes(struct.pack("<d", 43.) + b"broken")
            replies = [ws.receive_json(), ws.receive_json()]
            assert sorted(r["ts"] for r in replies if r["type"] == "dropped") == [42., 43.]
        ws.send_bytes(_frame_msg(_jpeg()))
        assert ws.receive_json()["type"] == "result"


def test_inflight_result_cannot_cross_model_switch(monkeypatch):
    from threading import Event
    started, release = Event(), Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(engine, "process_frame", slow)
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(struct.pack("<d", 42.) + _jpeg())
        assert started.wait(5)
        try:
            ws.send_json({"type": "set_model", "key": "user1"})
            assert ws.receive_json()["type"] == "model_changed"
        finally:
            release.set()
        assert ws.receive_json() == {"type": "dropped", "ts": 42.}
        ws.send_bytes(_frame_msg(_jpeg()))
        assert ws.receive_json()["model_key"] == "user1"


def test_model_locked_even_when_recording_view_is_hidden():
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "control", "mode": "m6", "action": "start"})
        ws.send_json({"type": "set_mode", "mode": "m3"})
        ws.send_json({"type": "set_model", "key": "user1"})
        assert ws.receive_json()["type"] == "model_error"
        ws.send_json({"type": "camera_off"})
        assert ws.receive_json()["type"] == "snapshot"
        ws.send_json({"type": "set_model", "key": "user1"})
        assert ws.receive_json()["type"] == "model_changed"
